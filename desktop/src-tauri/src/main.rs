#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tauri::{
    menu::{Menu, MenuItem},
    webview::WebviewWindowBuilder,
    Manager, WebviewUrl,
};

struct Backend(Mutex<Child>);

fn backend_path(app: &tauri::AppHandle) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let mut path = app
        .path()
        .resource_dir()?
        .join("backend")
        .join("emd-backend");
    if cfg!(target_os = "windows") {
        path.set_extension("exe");
    }
    Ok(path)
}

fn available_port() -> Result<u16, Box<dyn std::error::Error>> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

fn wait_for_backend(port: u16, child: &mut Child) -> Result<(), Box<dyn std::error::Error>> {
    let address = ("127.0.0.1", port)
        .to_socket_addrs()?
        .next()
        .ok_or("Could not resolve local backend address")?;
    let deadline = Instant::now() + Duration::from_secs(20);

    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            return Err(format!("The local analysis service exited with {status}").into());
        }
        if let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(250)) {
            stream.set_read_timeout(Some(Duration::from_millis(250)))?;
            stream.write_all(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )?;
            let mut response = [0; 64];
            if let Ok(size) = stream.read(&mut response) {
                if response[..size].starts_with(b"HTTP/1.1 200")
                    || response[..size].starts_with(b"HTTP/1.0 200")
                {
                    return Ok(());
                }
            }
        }
        thread::sleep(Duration::from_millis(100));
    }

    Err("The local analysis service did not start within 20 seconds".into())
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let backend = backend_path(app.handle())?;
            let port = available_port()?;
            let port_string = port.to_string();
            let mut child = Command::new(&backend)
                .args(["--host", "127.0.0.1", "--port", &port_string])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|error| {
                    std::io::Error::other(format!(
                        "Could not start local analysis service at {backend:?}: {error}"
                    ))
                })?;

            if let Err(error) = wait_for_backend(port, &mut child) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(std::io::Error::other(error.to_string()).into());
            }
            app.manage(Backend(Mutex::new(child)));

            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&quit])?;
            let window =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                    .initialization_script(&format!(
                        "window.EXPLAIN_MY_DATA_API_URL = 'http://127.0.0.1:{port}';"
                    ))
                    .title("Explain My Data")
                    .inner_size(1200.0, 820.0)
                    .min_inner_size(800.0, 600.0)
                    .menu(menu)
                    .build()?;

            window.set_focus()?;
            Ok(())
        })
        .on_menu_event(|app, event| {
            if event.id() == "quit" {
                app.exit(0);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building desktop application")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(backend) = app.try_state::<Backend>() {
                    if let Ok(mut child) = backend.0.lock() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        });
}
