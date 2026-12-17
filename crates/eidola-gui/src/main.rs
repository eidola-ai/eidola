use eidola_gui::lifecycle::{LaunchOptions, USAGE};

fn main() {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string().unwrap_or_else(|_| {
                eprintln!("eidola-gui: arguments must be valid UTF-8");
                std::process::exit(2);
            })
        })
        .collect();
    if LaunchOptions::wants_help(&args) {
        print!("{USAGE}");
        return;
    }
    let opts = LaunchOptions::parse(&args).unwrap_or_else(|message| {
        eprintln!("eidola-gui: {message}");
        std::process::exit(2);
    });
    eidola_gui::run_with(opts);
}
