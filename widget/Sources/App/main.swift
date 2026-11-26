// MacroDSGE.app: the container the desktop widget lives in.
//
//   MacroDSGE --reload-widgets   ask macOS to redraw the widget now (the daily job runs this)
//   MacroDSGE                    open a window with the full readout (also what a click on the widget does)

import AppKit
import SwiftUI
import WidgetKit

if CommandLine.arguments.contains("--reload-widgets") {
    WidgetCenter.shared.reloadAllTimelines()
    RunLoop.main.run(until: Date().addingTimeInterval(1.5))
    exit(0)
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow?
    let model = ReportModel()

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let appItem = NSMenuItem()
        menu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        appMenu.addItem(withTitle: "退出", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        NSApp.mainMenu = menu

        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 640),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                              backing: .buffered, defer: false)
        window.title = "宏观日报"
        window.titlebarAppearsTransparent = true
        window.contentView = NSHostingView(rootView: ReportView(model: model))
        window.center()
        window.setFrameAutosaveName("MacroDSGEReport")
        window.makeKeyAndOrderFront(nil)
        self.window = window
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        window?.makeKeyAndOrderFront(nil)
        return true
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
