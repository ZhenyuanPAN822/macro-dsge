// Two desktop widgets: "宏观 · DSGE" (the model's reading: position vs steady state,
// what each agent is doing, the dominant shock) and "宏观解读" (DeepSeek's explanation).
// It only reads the files the daily job writes; it never runs the model.

import SwiftUI
import WidgetKit

struct MacroEntry: TimelineEntry {
    let date: Date
    let reading: MacroReading
}

struct MacroProvider: TimelineProvider {
    func placeholder(in context: Context) -> MacroEntry {
        MacroEntry(date: Date(), reading: MacroSample.reading)
    }

    func getSnapshot(in context: Context, completion: @escaping (MacroEntry) -> Void) {
        let reading = MacroStore.load()
        completion(MacroEntry(date: Date(), reading: reading.snapshot == nil ? MacroSample.reading : reading))
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<MacroEntry>) -> Void) {
        // The daily job also asks for a reload right after it writes; this is the fallback.
        let now = Date()
        let entry = MacroEntry(date: now, reading: MacroStore.load(now: now))
        completion(Timeline(entries: [entry], policy: .after(now.addingTimeInterval(30 * 60))))
    }
}

struct MacroWidgetView: View {
    @Environment(\.widgetFamily) private var family
    let entry: MacroEntry

    var body: some View {
        switch family {
        case .systemMedium: MediumMacroView(reading: entry.reading)
        case .systemLarge: LargeMacroView(reading: entry.reading)
        default: SmallMacroView(reading: entry.reading)
        }
    }
}

struct MacroWidget: Widget {
    var body: some WidgetConfiguration {
        StaticConfiguration(kind: "MacroDSGE", provider: MacroProvider()) { entry in
            MacroWidgetView(entry: entry)
                .containerBackground(for: .widget) { MacroBackground() }
        }
        .configurationDisplayName("宏观 · DSGE")
        .description("纽约联储 DSGE 模型的读数：经济相对稳态的位置、家庭厂商央行等各主体在做什么、今天由什么冲击推动。")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge])
    }
}

struct MacroAnalysisView: View {
    @Environment(\.widgetFamily) private var family
    let entry: MacroEntry

    var body: some View {
        switch family {
        case .systemMedium: MediumAnalysisView(reading: entry.reading)
        default: SmallAnalysisView(reading: entry.reading)
        }
    }
}

/// Sits next to the numbers: DeepSeek's one or two sentences on why today moved.
/// A click opens the app, which shows the full analysis and the news it cites.
struct MacroAnalysisWidget: Widget {
    var body: some WidgetConfiguration {
        StaticConfiguration(kind: "MacroDSGEAnalysis", provider: MacroProvider()) { entry in
            MacroAnalysisView(entry: entry)
                .containerBackground(for: .widget) { MacroBackground() }
        }
        .configurationDisplayName("宏观解读")
        .description("DeepSeek 结合模型结果、当天数据和新闻，用一两句话解释今天为什么这样变。点开看完整分析。")
        .supportedFamilies([.systemSmall, .systemMedium])
    }
}

@main
struct MacroWidgetBundle: WidgetBundle {
    var body: some Widget {
        MacroWidget()
        MacroAnalysisWidget()
    }
}
