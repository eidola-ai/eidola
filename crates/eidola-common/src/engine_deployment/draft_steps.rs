//! [`DraftSteps`]: the draft width of a node whose width follows its load.

/// The draft widths a node steps through as more sequences run at once, widest first, each
/// but the last with the numbers of running sequences between which it gives way and
/// returns. A node without steps drafts one width, `DRAFT_TOKENS`, whatever its load.
///
/// # What the width may depend on
///
/// **The number of running sequences, now and at the steps before, and nothing else.** A
/// width shows in the time every running request's tokens take. That number already shows
/// there, since a step takes longer the more sequences it holds. What any one request
/// holds must not: not its text, its length or its sampling, and not how many of its drafts
/// were kept, which follows from its text. [`DraftSteps::after`] therefore takes the number
/// alone, and nothing else may be added to it.
///
/// What a request emits is the same at every width.
///
/// # Spelling
///
/// `7:6-8,3:48-64,0` drafts 7 tokens until more than 8 sequences run and again once 6 or
/// fewer do, 3 until more than 64 run and again at 48 or fewer, and none beyond. Between
/// the two numbers of a step the width stays what it was, so a load that hovers at one
/// does not change it every step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftSteps {
    /// Strictly narrower one after another.
    widths: Vec<u32>,
    /// Between each width and the next, `(back, most)`: the wider one gives way above
    /// `most` running sequences and returns at `back` or fewer.
    between: Vec<(u32, u32)>,
}

impl DraftSteps {
    /// The steps `text` spells, or what is wrong with it.
    pub fn parse(text: &str) -> Result<Self, String> {
        let number = |s: &str| {
            let plain = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            (plain.then(|| s.parse::<u32>().ok()).flatten())
                .ok_or_else(|| "expected steps such as `7:6-8,3:48-64,0`".to_string())
        };
        let (mut widths, mut between) = (Vec::new(), Vec::new());
        let mut steps = text.split(',').peekable();
        while let Some(step) = steps.next() {
            let width = match (step.split_once(':'), steps.peek()) {
                (Some((width, range)), Some(_)) => {
                    let (back, most) = range.split_once('-').unwrap_or((range, ""));
                    between.push((number(back)?, number(most)?));
                    number(width)?
                }
                (None, None) => number(step)?,
                (Some(_), None) => return Err("the last width has no limit to name".into()),
                (None, Some(_)) => return Err("every width but the last names its limits".into()),
            };
            widths.push(width);
        }
        if widths.windows(2).any(|w| w[0] <= w[1]) {
            return Err("each width must be narrower than the one before".into());
        }
        let mut before = 0;
        for &(back, most) in &between {
            if back <= before {
                return Err("each step must return above where the one before gives way".into());
            }
            if most <= back {
                return Err("a width must return at fewer sequences than it gives way at".into());
            }
            before = most;
        }
        Ok(Self { widths, between })
    }

    /// The widest, which everything that holds drafts is sized for.
    pub fn widest(&self) -> u32 {
        self.widths[0]
    }

    /// The width of step `at`.
    pub fn width(&self, at: usize) -> u32 {
        self.widths[at]
    }

    /// Each width, and the most sequences that run at it; none for the last.
    pub fn widths(&self) -> impl Iterator<Item = (u32, Option<u32>)> + '_ {
        let most = self.between.iter().map(|b| Some(b.1)).chain([None]);
        self.widths.iter().copied().zip(most)
    }

    /// The step that follows step `at` while `running` sequences run. It takes nothing else
    /// of them ([what the width may depend on](Self#what-the-width-may-depend-on)).
    pub fn after(&self, at: usize, running: u32) -> usize {
        let mut at = at;
        while self.between.get(at).is_some_and(|b| running > b.1) {
            at += 1;
        }
        while at > 0 && running <= self.between[at - 1].0 {
            at -= 1;
        }
        at
    }
}

/// Muse Glimmer 1.5's on one B200, where drafting was measured to pay: 7 drafts for a few
/// sequences, 3 up to 64. Nothing was measured between 64, where 3 drafts gain 4 % in
/// conversations, and 128, where they cost 3 %, so none are drafted past 64.
impl Default for DraftSteps {
    fn default() -> Self {
        Self {
            widths: vec![7, 3, 0],
            between: vec![(6, 8), (48, 64)],
        }
    }
}

impl core::fmt::Display for DraftSteps {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (width, (back, most)) in self.widths.iter().zip(&self.between) {
            write!(f, "{width}:{back}-{most},")?;
        }
        write!(f, "{}", self.widths[self.widths.len() - 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_read_as_they_are_written() {
        for text in [
            "7:6-8,3:48-64,0",
            "3:1-2,0",
            "5",
            "0",
            "15:1-4,7:5-9,2:10-90,1",
        ] {
            assert_eq!(DraftSteps::parse(text).unwrap().to_string(), text);
        }
        let default = DraftSteps::default();
        assert_eq!(DraftSteps::parse(&default.to_string()), Ok(default));
    }

    #[test]
    fn steps_that_could_not_hold_are_refused() {
        for (text, why) in [
            ("", "expected"),
            ("x", "expected"),
            ("+3", "expected"),
            ("3:1,0", "expected"),
            ("3:-4,0", "expected"),
            ("3:4-,0", "expected"),
            ("3: 1-4,0", "expected"),
            ("3:1-4,4294967296", "expected"),
            ("3:1-4", "no limit"),
            ("3,0", "names its limits"),
            ("3:1-4,", "expected"),
            ("3:1-4,3", "narrower"),
            ("3:1-4,7", "narrower"),
            ("3:4-4,0", "fewer"),
            ("3:5-4,0", "fewer"),
            ("3:0-4,0", "above"),
            ("7:2-8,3:8-20,0", "above"),
            ("7:2-8,3:4-20,0", "above"),
        ] {
            let err = DraftSteps::parse(text).unwrap_err();
            assert!(err.contains(why), "{text:?}: {err}");
        }
    }

    /// Against the rule as it is written, from every step and at every number running.
    #[test]
    fn a_width_gives_way_above_its_limit_and_returns_below() {
        let steps = DraftSteps::parse("7:6-8,3:48-64,0").unwrap();
        for running in 0..200 {
            let held: &[usize] = match running {
                0..=6 => &[0],
                7..=8 => &[0, 1],
                9..=48 => &[1],
                49..=64 => &[1, 2],
                _ => &[2],
            };
            for at in 0..3 {
                let next = steps.after(at, running);
                assert!(held.contains(&next), "{running} from {at}: {next}");
                // Where the number leaves a choice, the width stays if it may, and else
                // moves no further than it must.
                let nearest = held.iter().min_by_key(|s| s.abs_diff(at)).unwrap();
                assert_eq!(next, *nearest, "{running} from {at}");
                assert_eq!(steps.after(next, running), next);
            }
        }
    }

    /// A load that moves between a step's two numbers changes the width once.
    #[test]
    fn a_load_at_a_boundary_does_not_flip_the_width() {
        let steps = DraftSteps::default();
        let (mut at, mut changes) = (0, 0);
        for turn in 0..1000 {
            let next = steps.after(at, if turn % 2 == 0 { 65 } else { 49 });
            changes += u32::from(next != at);
            at = next;
        }
        assert_eq!((steps.width(at), changes), (0, 1));
    }
}
