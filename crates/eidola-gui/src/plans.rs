//! Shared plans-list presentation: hairline-rule rows (name · price, credits
//! underneath), no cards. Used by both the onboarding window's plans slide
//! (`onboarding/`) and the Settings Account pane (`account.rs`) so the two
//! surfaces stay pixel-identical instead of drifting apart.
//!
//! The copy is `locales/*/plans.ftl`, in the reader's language on both
//! surfaces.

use std::rc::Rc;

use gpui::{
    App, ClickEvent, Div, InteractiveElement, ParentElement, Role, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};

use eidola_app_core::{PriceCadence, PriceInfo};

use crate::i18n::msg;
use crate::probe::Probe;

/// Handler invoked with the clicked plan's price id.
pub type PlanSelectHandler = Rc<dyn Fn(String, &mut Window, &mut App)>;

/// The credits line for one plan: how many, and when they expire.
///
/// `credits` is grouped for reading and the raw count rides beside it so the
/// noun and its verb can agree — the balance readout's shape.
fn credits_line(credits: i64, recurring: bool, cx: &App) -> SharedString {
    let amount = format_credits(cx, credits);
    if recurring {
        msg::plans_credits_recurring(cx, credits, amount)
    } else {
        msg::plans_credits_one_time(cx, credits, amount)
    }
}

/// A price's own line: what it costs, and how often.
///
/// **The amount is not re-formatted here** — `amount_display` is the upstream's
/// figure already written out, and the price a reader is charged is quoted as
/// the seller states it. What *is* localized is the words around it: the
/// cadence, and the one case that is a word rather than a number.
fn price_line(price: &PriceInfo, cx: &App) -> SharedString {
    if price.amount.is_none() {
        return msg::plans_free(cx);
    }
    let amount = price.amount_display.clone();
    match &price.cadence {
        PriceCadence::OneTime => SharedString::from(amount),
        PriceCadence::Every { interval, count } => {
            msg::plans_price_cadence(cx, *count, interval.clone(), amount)
        }
    }
}

/// The plans a surface may offer given whether a subscription is already in
/// force.
///
/// With one in force the server refuses to start a second, so listing
/// recurring plans would only sell a refusal — the subscription itself is
/// managed through the billing portal instead. One-time top-ups are
/// unaffected and stay offered, which is why this filters rather than
/// hiding the list.
///
/// The test is [`PriceCadence::OneTime`] — the typed half, not the rendered
/// `recurrence` string it is derived from: a presentation string is the wrong
/// thing to branch on, and this one is worded per locale.
pub fn offered_plans(prices: &[PriceInfo], subscribed: bool) -> Vec<PriceInfo> {
    prices
        .iter()
        .filter(|p| !subscribed || p.cadence == PriceCadence::OneTime)
        .cloned()
        .collect()
}

/// Render the plan rows themselves (no surrounding empty/error states —
/// those belong to the caller, which knows why the list might be empty).
/// `pending` marks the plan whose checkout request is currently in flight;
/// its price line is replaced by "Opening checkout…" (a real request — the
/// no-fake-states rule).
pub fn plan_rows(
    prices: &[PriceInfo],
    pending: Option<&str>,
    on_select: PlanSelectHandler,
    name_prefix: &str,
    cx: &App,
) -> Stateful<Div> {
    let theme = cx.theme();
    // The plan list is a single-select listbox; each caller scopes its row
    // probe names (`{prefix}/plan/{idx}`) so the same shared component is
    // addressable in both the onboarding and Settings hosts.
    let mut list = v_flex()
        .id(SharedString::from(format!("{name_prefix}/plans")))
        .probe(
            format!("{name_prefix}/plans"),
            Role::ListBox,
            msg::plans_list(cx),
        )
        .w_full();

    for (idx, price) in prices.iter().enumerate() {
        let opening = pending == Some(price.id.as_str());
        let price_line = if opening {
            msg::plans_opening_checkout(cx)
        } else {
            price_line(price, cx)
        };
        // Conspicuous expiry disclosure at the point of purchase — must stay
        // consistent with the published terms (www/pages/terms.md) and the
        // server's webhook expiry logic (period end vs. one year).
        let recurring = price.cadence != PriceCadence::OneTime;
        let mut subline = credits_line(price.credits, recurring, cx);
        if let Some(desc) = price.product_description.as_deref() {
            subline = msg::plans_credits_described(cx, subline.to_string(), desc.to_string());
        }
        let price_id = price.id.clone();
        let on_select = on_select.clone();
        let plan_aria =
            msg::plans_option_name(cx, price.product_name.clone(), price_line.to_string());

        list = list.child(
            v_flex()
                .id(("plan", idx))
                // Name and price make the option's name; the subline — how many
                // credits, and the expiry disclosure that must stay visible at
                // the point of purchase — is the value, so it is not lost to a
                // reader who only hears the row's name.
                .probe_value(
                    format!("{name_prefix}/plan/{idx}"),
                    Role::ListBoxOption,
                    plan_aria,
                    subline.clone(),
                )
                .aria_selected(opening)
                .aria_position_in_set(idx)
                .aria_size_of_set(prices.len())
                .w_full()
                .py_3()
                .gap_1()
                .border_t_1()
                .border_color(theme.border)
                .cursor_pointer()
                .hover(|s| s.bg(theme.muted.opacity(0.35)))
                .on_click(move |_: &ClickEvent, window, cx| {
                    on_select(price_id.clone(), window, cx);
                })
                .child(
                    h_flex()
                        .w_full()
                        .justify_between()
                        .items_baseline()
                        .child(div().child(SharedString::from(price.product_name.clone())))
                        .child(
                            div()
                                .id(("plan-price", idx))
                                // The request under way is said as it starts:
                                // the row's own name changes too, but a name is
                                // only read when the reader comes back to it.
                                .when(opening, |el| {
                                    el.probe_value(
                                        format!("{name_prefix}/plan/{idx}/opening"),
                                        Role::Status,
                                        price_line.clone(),
                                        price_line.clone(),
                                    )
                                })
                                .text_color(theme.muted_foreground)
                                .child(price_line),
                        ),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(subline),
                ),
        );
    }
    // Closing hairline under the last row.
    list.child(div().w_full().h(px(1.)).bg(theme.border))
}

/// A credit amount grouped as the reader's language groups it (credits are
/// micro-USD denominated, so the magnitudes are large).
pub fn format_credits(cx: &App, credits: i64) -> String {
    crate::i18n::fmt::number(cx, credits)
}

#[cfg(test)]
mod tests {
    use super::offered_plans;
    use eidola_app_core::{PriceAmount, PriceCadence, PriceInfo};

    fn price(id: &str, cadence: PriceCadence) -> PriceInfo {
        PriceInfo {
            id: id.to_string(),
            product_name: id.to_string(),
            product_description: None,
            amount_display: "10.00 USD".to_string(),
            recurrence: match &cadence {
                PriceCadence::OneTime => String::new(),
                PriceCadence::Every { interval, .. } => format!("/{interval}"),
            },
            credits: 10_000_000,
            amount: Some(PriceAmount {
                minor_units: 1_000,
                currency: "USD".to_string(),
            }),
            cadence,
        }
    }

    fn monthly() -> PriceCadence {
        PriceCadence::Every {
            interval: "month".to_string(),
            count: 1,
        }
    }

    #[test]
    fn without_a_subscription_every_plan_is_offered() {
        let prices = [
            price("topup", PriceCadence::OneTime),
            price("monthly", monthly()),
        ];
        let offered = offered_plans(&prices, false);
        assert_eq!(offered.len(), 2);
    }

    #[test]
    fn with_a_subscription_only_one_time_top_ups_are_offered() {
        let prices = [
            price("topup", PriceCadence::OneTime),
            price("monthly", monthly()),
        ];
        let offered = offered_plans(&prices, true);
        assert_eq!(offered.len(), 1);
        assert_eq!(offered[0].id, "topup");
    }
}
