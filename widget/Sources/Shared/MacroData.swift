// Reads output/latest.json and output/status.json written by `macro-dsge update`.
// Shared by the widget, the app and the preview renderer.

import Foundation

struct MacroSnapshot: Decodable {
    let asOf: String
    let generatedAt: String
    let quarter: Quarter
    let compare: Compare
    let watchlist: [Row]
    let brief: Brief?
    let agents: [Agent]?
    let data: DataInfo?
    let markets: [Market]?
    let story: Story?

    /// The model's structural reading (src/macro_dsge/story.py): where the economy is
    /// relative to steady state, what each agent is doing, and the dominant shock.
    struct Story: Decodable {
        let position: Position
        let agents: [StoryAgent]
        let driver: Drivers
    }
    struct Position: Decodable { let reading: String; let outputGap: Double; let steady: [Steady] }
    struct Steady: Decodable, Identifiable {
        let name: String
        let value: Double
        let day: Double?
        let week: Double?
        var id: String { name }
    }
    struct StoryAgent: Decodable, Identifiable {
        let id: String
        let name: String
        let mechanism: String
        let state: String
        let metric: Metric
        let day: Move?
        let week: Move?
    }
    struct Metric: Decodable { let name: String; let value: Double; let unit: String }
    struct Move: Decodable { let arrow: Int; let text: String; let change: Double; let z: Double? }
    struct Drivers: Decodable { let day: Driver?; let week: Driver? }
    struct Driver: Decodable { let group: String; let name: String; let fullName: String; let effects: [Effect] }
    struct Effect: Decodable, Identifiable { let name: String; let change: Double; var id: String { name } }

    struct Quarter: Decodable { let current: String; let progress: Double }
    struct Compare: Decodable { let day: Meta?; let week: Meta? }
    struct Meta: Decodable { let asOf: String; let days: Int; let quarterChanged: Bool }
    struct Row: Decodable, Identifiable {
        let id: String
        let name: String
        let fullName: String
        let unit: String
        let value: Double
        let changes: Changes
    }
    struct Changes: Decodable { let day: Change?; let week: Change? }
    struct Change: Decodable { let change: Double; let z: Double?; let direction: String }
    struct Brief: Decodable {
        let headline: String
        let detail: String?
        let explain: String?
        let agents: [AgentNote]?
        let sources: [Source]?
        let source: String
        let generatedAt: String?

        var byDeepSeek: Bool { source.hasPrefix("deepseek") }
        var model: String { source.replacingOccurrences(of: "deepseek:", with: "") }
    }
    /// DeepSeek's note on one agent: its move today and why, by the agent's mechanism.
    struct AgentNote: Decodable, Identifiable {
        let agent: String
        let move: String
        let why: String
        var id: String { agent }
    }
    struct Source: Decodable, Identifiable {
        let id: String
        let title: String
        let source: String
        let url: String
        let published: String
    }
    struct Market: Decodable, Identifiable {
        let symbol: String
        let name: String
        let date: String
        let dayPct: Double
        let weekPct: Double
        var id: String { symbol }
    }
    struct Agent: Decodable { let name: String; let moves: Moves? }
    struct Moves: Decodable { let day: String?; let week: String? }
    struct DataInfo: Decodable { let seriesUpdates: Updates? }
    struct Updates: Decodable { let day: [Update]?; let week: [Update]? }
    struct Update: Decodable {
        let series: String
        let lastObservation: String
        let previousObservation: String?
        let lastValue: Double?
        let previousValue: Double?
    }
}

struct MacroStatus: Decodable {
    let ok: Bool
    let lastAttempt: String
    let asOf: String
    let latestSnapshot: String?
    let error: String?
}

/// What the views show: the snapshot plus whether it can be trusted as today's.
struct MacroReading {
    var snapshot: MacroSnapshot?
    var status: MacroStatus?
    var loadError: String?
    var now: Date = Date()

    /// A warning for the footer, or nil when the data are current.
    var staleNote: String? {
        if let status, !status.ok { return "上次更新失败" }
        guard let snapshot else { return nil }
        guard let day = MacroFormat.day(snapshot.asOf) else { return nil }
        let cal = Calendar.current
        let age = cal.dateComponents([.day], from: cal.startOfDay(for: day), to: cal.startOfDay(for: now)).day ?? 0
        let hour = cal.component(.hour, from: now)
        if age >= 2 || (age == 1 && hour >= 11) {
            return "数据停在 " + MacroFormat.monthDay(snapshot.asOf)
        }
        return nil
    }

    var updatedText: String {
        guard let snapshot else { return "" }
        return MacroFormat.updated(snapshot.generatedAt, now: now)
    }
}

enum MacroStore {
    /// The real home folder; inside the widget's sandbox NSHomeDirectory() is the container.
    static var realHome: URL {
        if let pw = getpwuid(getuid()), let dir = pw.pointee.pw_dir {
            return URL(fileURLWithPath: String(cString: dir), isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }

    static var outputDirectory: URL {
        let relative = Bundle.main.object(forInfoDictionaryKey: "MacroDSGEOutput") as? String
            ?? "Projects/macro-dsge/output"
        return realHome.appendingPathComponent(relative, isDirectory: true)
    }

    static func load(from directory: URL = outputDirectory, now: Date = Date()) -> MacroReading {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        var reading = MacroReading(now: now)
        do {
            let data = try Data(contentsOf: directory.appendingPathComponent("latest.json"))
            reading.snapshot = try decoder.decode(MacroSnapshot.self, from: data)
        } catch {
            reading.loadError = (error as NSError).domain == NSCocoaErrorDomain
                && (error as NSError).code == NSFileReadNoSuchFileError
                ? "还没有数据" : "读不到数据"
        }
        if let data = try? Data(contentsOf: directory.appendingPathComponent("status.json")) {
            reading.status = try? decoder.decode(MacroStatus.self, from: data)
        }
        return reading
    }
}

enum MacroFormat {
    /// "+0.31", "−0.12" (true minus sign), "0.00" for anything that rounds to zero.
    static func signed(_ x: Double?) -> String {
        guard let x else { return "—" }
        let r = (x * 100).rounded() / 100
        if r == 0 { return "0.00" }
        return (r > 0 ? "+" : "−") + String(format: "%.2f", abs(r))
    }

    /// Sign of a change written as text ("+0.79", "−0.30", "-0.3").
    static func sign(_ text: String) -> Int {
        let t = text.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("+") { return Double(t.dropFirst()).map { $0 == 0 ? 0 : 1 } ?? 1 }
        if t.hasPrefix("-") || t.hasPrefix("−") { return -1 }
        return 0
    }

    static func percent(_ x: Double) -> String {
        x == 0 ? "0.00%" : (x > 0 ? "+" : "−") + String(format: "%.2f%%", abs(x))
    }

    static func sign(_ x: Double?) -> Int {
        guard let x else { return 0 }
        let r = (x * 100).rounded() / 100
        return r > 0 ? 1 : (r < 0 ? -1 : 0)
    }

    static func value(_ row: MacroSnapshot.Row) -> String {
        let unit = row.unit.hasPrefix("百分点") ? "pp" : (row.unit.hasPrefix("%") ? "%" : "")
        return String(format: "%.2f", row.value) + unit
    }

    static func day(_ iso: String) -> Date? {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        return f.date(from: String(iso.prefix(10)))
    }

    static func monthDay(_ iso: String) -> String {
        let parts = iso.prefix(10).split(separator: "-")
        guard parts.count == 3 else { return iso }
        return "\(Int(parts[1]) ?? 0)月\(Int(parts[2]) ?? 0)日"
    }

    /// A news timestamp with its UTC offset ("2026-11-25T13:31:00+00:00"), shown in local time.
    static func newsTime(_ iso: String, now: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        var t: Date?
        for format in ["yyyy-MM-dd'T'HH:mm:ssXXXXX", "yyyy-MM-dd'T'HH:mmXXXXX"] where t == nil {
            f.dateFormat = format
            t = f.date(from: iso)
        }
        guard let t else { return "" }
        let out = DateFormatter()
        out.locale = Locale(identifier: "zh_CN")
        out.dateFormat = Calendar.current.isDate(t, inSameDayAs: now) ? "HH:mm" : "M月d日 HH:mm"
        return out.string(from: t)
    }

    static func updated(_ isoDateTime: String, now: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        guard let t = f.date(from: isoDateTime) else { return "" }
        let out = DateFormatter()
        out.locale = Locale(identifier: "zh_CN")
        out.dateFormat = Calendar.current.isDate(t, inSameDayAs: now) ? "HH:mm" : "M月d日 HH:mm"
        return out.string(from: t)
    }
}
