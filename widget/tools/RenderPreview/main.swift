// Renders the widget faces to PNG for design checks, without installing anything.
//   widget/build.sh preview   →  widget/build/preview-*.png

import AppKit
import SwiftUI

@MainActor
func render<V: View>(_ face: V, size: CGSize, dark: Bool, to url: URL) {
    let card = face
        .padding(16)
        .frame(width: size.width, height: size.height)
        .background(MacroBackground())
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .padding(24)
        .background(dark ? Color(white: 0.20) : Color(red: 0.80, green: 0.84, blue: 0.90))
        .environment(\.colorScheme, dark ? .dark : .light)
    let renderer = ImageRenderer(content: card)
    renderer.scale = 2
    NSAppearance(named: dark ? .darkAqua : .aqua)!.performAsCurrentDrawingAppearance {
        guard let cg = renderer.cgImage else { return }
        let rep = NSBitmapImageRep(cgImage: cg)
        try? rep.representation(using: .png, properties: [:])?.write(to: url)
    }
}

let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")
let reading = MacroStore.load()
MainActor.assumeIsolated {
    for dark in [false, true] {
        let tag = dark ? "dark" : "light"
        render(SmallMacroView(reading: reading), size: CGSize(width: 170, height: 170), dark: dark,
               to: out.appendingPathComponent("preview-small-\(tag).png"))
        render(MediumMacroView(reading: reading), size: CGSize(width: 364, height: 170), dark: dark,
               to: out.appendingPathComponent("preview-medium-\(tag).png"))
        render(LargeMacroView(reading: reading), size: CGSize(width: 364, height: 382), dark: dark,
               to: out.appendingPathComponent("preview-large-\(tag).png"))
        render(SmallAnalysisView(reading: reading), size: CGSize(width: 170, height: 170), dark: dark,
               to: out.appendingPathComponent("preview-analysis-small-\(tag).png"))
        render(MediumAnalysisView(reading: reading), size: CGSize(width: 364, height: 170), dark: dark,
               to: out.appendingPathComponent("preview-analysis-medium-\(tag).png"))
    }
}
print("wrote previews to \(out.path)")
