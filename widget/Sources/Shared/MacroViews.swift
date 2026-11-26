// Widget faces. They show the DSGE reading, not the data: where the economy is
// relative to steady state, what each agent is doing (and why, by its mechanism),
// and which shock is driving today's change.
//
// Arrows follow the agent's key quantity: red up, green down, as in Chinese market
// apps; swap MacroStyle.up / .down for the US convention. A bold arrow (↑ ↓) means
// at least half a standard deviation; a slanted one (↗ ↘) a smaller move.

import SwiftUI

enum MacroStyle {
    static let up = Color.red
    static let down = Color.green

    static func color(_ sign: Int) -> Color {
        sign > 0 ? up : (sign < 0 ? down : Color.secondary)
    }
}

/// White in light mode, the system's widget gray in dark mode.
struct MacroBackground: View {
    @Environment(\.colorScheme) private var scheme
    var body: some View {
        scheme == .dark ? Color(red: 0.11, green: 0.11, blue: 0.12) : Color.white
    }
}

struct ChangeLabel: View {
    let change: Double?
    var size: CGFloat = 12

    var body: some View {
        Text(MacroFormat.signed(change))
            .font(.system(size: size, weight: .semibold).monospacedDigit())
            .foregroundStyle(MacroStyle.color(MacroFormat.sign(change)))
            .lineLimit(1)
            .minimumScaleFactor(0.8)
    }
}

struct MoveArrow: View {
    let move: MacroSnapshot.Move?
    var size: CGFloat = 10

    var body: some View {
        let arrow = move?.arrow ?? 0
        let symbol = [-2: "arrow.down", -1: "arrow.down.right", 1: "arrow.up.right", 2: "arrow.up"][arrow] ?? "minus"
        Image(systemName: symbol)
            .font(.system(size: size, weight: abs(arrow) == 2 ? .heavy : .semibold))
            .foregroundStyle(move == nil ? Color.secondary.opacity(0.4) : MacroStyle.color(arrow))
            .frame(width: size + 4)
    }
}

/// "↑ 提价意愿增强": the arrow and the agent's move in words.
struct MoveLabel: View {
    let move: MacroSnapshot.Move?
    var size: CGFloat = 10.5

    var body: some View {
        HStack(spacing: 2) {
            MoveArrow(move: move, size: size - 1)
            Text(move?.text ?? "—")
                .font(.system(size: size, weight: abs(move?.arrow ?? 0) == 2 ? .semibold : .regular))
                .foregroundStyle(move?.arrow == 0 || move == nil ? AnyShapeStyle(.tertiary) : AnyShapeStyle(.primary))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
        }
    }
}

struct DSGETitle: View {
    var body: some View {
        Text("宏观 · DSGE")
            .font(.system(size: 12, weight: .bold))
            .foregroundStyle(Color.accentColor)
    }
}

struct MacroFooter: View {
    let reading: MacroReading

    var body: some View {
        Group {
            if let note = reading.staleNote {
                Label(note, systemImage: "exclamationmark.triangle.fill")
                    .labelStyle(.titleAndIcon)
                    .foregroundStyle(.orange)
            } else {
                Text("\(reading.updatedText) 更新")
                    .foregroundStyle(.tertiary)
            }
        }
        .font(.system(size: 9.5, weight: .medium))
        .lineLimit(1)
    }
}

/// "成本推动主导 → 通胀 +0.70，产出缺口 −0.13", or the stale-data warning.
struct DriverLine: View {
    let reading: MacroReading
    let story: MacroSnapshot.Story
    var effects = 2

    var body: some View {
        if reading.staleNote != nil {
            MacroFooter(reading: reading)
        } else if let d = story.driver.day {
            HStack(spacing: 3) {
                Text("\(d.name)主导").fontWeight(.semibold).foregroundStyle(.primary)
                ForEach(d.effects.prefix(effects)) { e in
                    Text(e.name).foregroundStyle(.secondary)
                    Text(MacroFormat.signed(e.change)).monospacedDigit()
                        .foregroundStyle(MacroStyle.color(MacroFormat.sign(e.change)))
                }
            }
            .font(.system(size: 9.5, weight: .medium))
            .lineLimit(1)
            .minimumScaleFactor(0.8)
        } else {
            Text("今日没有明显的主导冲击 · \(reading.updatedText) 更新")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundStyle(.tertiary)
                .lineLimit(1)
        }
    }
}

struct MacroEmptyView: View {
    let reading: MacroReading

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            DSGETitle()
            Spacer()
            Image(systemName: "chart.line.uptrend.xyaxis")
                .font(.system(size: 22, weight: .medium))
                .foregroundStyle(.secondary)
            Text(reading.loadError ?? "还没有数据").font(.system(size: 12, weight: .semibold))
            Text("等每日任务运行后显示").font(.system(size: 10)).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

enum StoryPick {
    /// The agents that moved most today (bold arrows first), for the small face.
    static func movers(_ story: MacroSnapshot.Story, count: Int) -> [MacroSnapshot.StoryAgent] {
        let ranked = story.agents.sorted {
            let a = (abs($0.day?.arrow ?? 0), abs($0.day?.z ?? 0))
            let b = (abs($1.day?.arrow ?? 0), abs($1.day?.z ?? 0))
            return a > b
        }
        return Array(ranked.prefix(count))
    }
}

// MARK: - 宏观 · DSGE: small, medium, large

struct SmallMacroView: View {
    let reading: MacroReading

    var body: some View {
        if let snapshot = reading.snapshot, let story = snapshot.story {
            VStack(alignment: .leading, spacing: 0) {
                DSGETitle()
                Text(story.position.reading)
                    .font(.system(size: 16, weight: .semibold))
                    .padding(.top, 3)
                Text(story.driver.day.map { "今日\($0.name)主导" } ?? "今日没有明显冲击")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.secondary)
                    .padding(.top, 1)
                Spacer(minLength: 6)
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(StoryPick.movers(story, count: 3)) { agent in
                        HStack(spacing: 5) {
                            Text(agent.name)
                                .font(.system(size: 11, weight: .semibold))
                                .lineLimit(1)
                                .fixedSize()
                                .frame(width: 36, alignment: .leading)
                            MoveLabel(move: agent.day, size: 11)
                        }
                    }
                }
                Spacer(minLength: 6)
                MacroFooter(reading: reading)
            }
        } else {
            MacroEmptyView(reading: reading)
        }
    }
}

/// One agent: name, where it is (its state), and today's / this week's move.
struct AgentRow: View {
    let agent: MacroSnapshot.StoryAgent
    var moveWidth: CGFloat = 92
    var size: CGFloat = 11

    var body: some View {
        HStack(spacing: 6) {
            Text(agent.name)
                .font(.system(size: size, weight: .semibold))
                .lineLimit(1)
                .frame(width: size * 3, alignment: .leading)
            Text(agent.state)
                .font(.system(size: size - 1))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .leading)
            MoveLabel(move: agent.day, size: size - 0.5)
                .frame(width: moveWidth, alignment: .leading)
            MoveArrow(move: agent.week, size: size - 1)
                .frame(width: 24)
        }
    }
}

struct AgentColumnHeader: View {
    var moveWidth: CGFloat = 92
    var leading: String = ""

    var body: some View {
        HStack(spacing: 6) {
            Text(leading).frame(maxWidth: .infinity, alignment: .leading)
            Text("今日").frame(width: moveWidth, alignment: .leading)
            Text("本周").frame(width: 24)
        }
        .font(.system(size: 9.5, weight: .semibold))
        .foregroundStyle(.tertiary)
        .lineLimit(1)
    }
}

struct MediumMacroView: View {
    let reading: MacroReading

    var body: some View {
        if let snapshot = reading.snapshot, let story = snapshot.story {
            VStack(alignment: .leading, spacing: 0) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    DSGETitle()
                    Text(story.position.reading)
                        .font(.system(size: 10.5, weight: .semibold))
                    Spacer(minLength: 4)
                    Text("今日").frame(width: 92, alignment: .leading)
                    Text("本周").frame(width: 24)
                }
                .lineLimit(1)
                .font(.system(size: 9.5, weight: .semibold))
                .foregroundStyle(.tertiary)
                Spacer(minLength: 4)
                VStack(spacing: 0) {
                    ForEach(story.agents.filter { $0.id != "anchors" }) { agent in
                        AgentRow(agent: agent)
                            .frame(maxHeight: .infinity)
                    }
                }
                Spacer(minLength: 4)
                DriverLine(reading: reading, story: story, effects: 3)
            }
        } else {
            MacroEmptyView(reading: reading)
        }
    }
}

struct LargeMacroView: View {
    let reading: MacroReading

    var body: some View {
        if let snapshot = reading.snapshot, let story = snapshot.story {
            VStack(alignment: .leading, spacing: 0) {
                HStack(alignment: .firstTextBaseline) {
                    DSGETitle()
                    Spacer()
                    MacroFooter(reading: reading)
                }
                // Where the economy is
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(story.position.reading).font(.system(size: 17, weight: .semibold))
                    Text("产出缺口 \(MacroFormat.signed(story.position.outputGap))%")
                        .font(.system(size: 10.5, weight: .medium).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .padding(.top, 4)
                SteadyGrid(steady: story.position.steady)
                    .padding(.top, 5)
                // What drove today
                VStack(alignment: .leading, spacing: 2) {
                    Text("今日主导冲击").font(.system(size: 9.5, weight: .semibold)).foregroundStyle(.tertiary)
                    if let d = story.driver.day {
                        HStack(alignment: .firstTextBaseline, spacing: 5) {
                            Text(d.fullName).font(.system(size: 12, weight: .semibold))
                            ForEach(d.effects.prefix(3)) { e in
                                HStack(spacing: 2) {
                                    Text(e.name).foregroundStyle(.secondary)
                                    Text(MacroFormat.signed(e.change)).monospacedDigit()
                                        .foregroundStyle(MacroStyle.color(MacroFormat.sign(e.change)))
                                }
                                .font(.system(size: 10, weight: .medium))
                            }
                        }
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    } else {
                        Text("没有明显的主导冲击").font(.system(size: 12, weight: .semibold))
                    }
                }
                .padding(.top, 8)
                Rectangle().fill(.quaternary).frame(height: 0.5).padding(.vertical, 7)
                // What each agent is doing
                AgentColumnHeader(leading: "各主体")
                VStack(spacing: 0) {
                    ForEach(story.agents) { agent in
                        AgentRow(agent: agent).frame(maxHeight: .infinity)
                    }
                }
                .padding(.top, 2)
                if let brief = snapshot.brief {
                    Rectangle().fill(.quaternary).frame(height: 0.5).padding(.vertical, 7)
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Image(systemName: "sparkles").font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(Color.accentColor)
                        Text(brief.headline).font(.system(size: 11.5, weight: .semibold)).lineLimit(1)
                    }
                    if let d = brief.detail, !d.isEmpty {
                        Text(d).font(.system(size: 10)).foregroundStyle(.secondary).lineLimit(2)
                            .padding(.top, 2)
                    }
                }
            }
        } else {
            MacroEmptyView(reading: reading)
        }
    }
}

/// Y, C, I, K, L, w relative to their steady-state paths, with this week's direction.
struct SteadyGrid: View {
    let steady: [MacroSnapshot.Steady]

    var body: some View {
        let columns = Array(repeating: GridItem(.flexible(), spacing: 6, alignment: .leading), count: 3)
        LazyVGrid(columns: columns, alignment: .leading, spacing: 3) {
            ForEach(steady) { s in
                HStack(spacing: 3) {
                    Text(s.name).font(.system(size: 10, weight: .medium)).foregroundStyle(.secondary)
                    Text(String(format: "%+.1f%%", s.value).replacingOccurrences(of: "-", with: "−"))
                        .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    let w = s.week ?? 0
                    if abs(w) >= 0.05 {
                        Image(systemName: w > 0 ? "arrow.up.right" : "arrow.down.right")
                            .font(.system(size: 8, weight: .bold))
                            .foregroundStyle(MacroStyle.color(w > 0 ? 1 : -1))
                    }
                }
                .lineLimit(1)
            }
        }
    }
}

// MARK: - 宏观解读: DeepSeek's one or two sentences on why today moved

struct AnalysisHeader: View {
    let snapshot: MacroSnapshot
    var showSource = false

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Image(systemName: "sparkles")
                .font(.system(size: 10, weight: .semibold))
            Text("今日解读")
                .font(.system(size: 12, weight: .bold))
            Spacer(minLength: 4)
            if showSource, let brief = snapshot.brief {
                Text(brief.byDeepSeek ? "DeepSeek" : "规则生成")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(.tertiary)
            }
        }
        .foregroundStyle(Color.accentColor)
    }
}

struct SmallAnalysisView: View {
    let reading: MacroReading

    var body: some View {
        if let snapshot = reading.snapshot, let brief = snapshot.brief {
            VStack(alignment: .leading, spacing: 5) {
                AnalysisHeader(snapshot: snapshot)
                Text(brief.headline)
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(2)
                    .minimumScaleFactor(0.85)
                    .fixedSize(horizontal: false, vertical: true)
                if let detail = brief.detail, !detail.isEmpty {
                    Text(detail)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineSpacing(1)
                        .lineLimit(5)
                }
                Spacer(minLength: 0)
                AnalysisFooter(reading: reading)
            }
        } else {
            MacroEmptyView(reading: reading)
        }
    }
}

struct MediumAnalysisView: View {
    let reading: MacroReading

    var body: some View {
        if let snapshot = reading.snapshot, let brief = snapshot.brief {
            VStack(alignment: .leading, spacing: 5) {
                AnalysisHeader(snapshot: snapshot, showSource: true)
                Text(brief.headline)
                    .font(.system(size: 14, weight: .semibold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                if let detail = brief.detail, !detail.isEmpty {
                    Text(detail)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineSpacing(1)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 2)
                if let notes = brief.agents, !notes.isEmpty {
                    Rectangle().fill(.quaternary).frame(height: 0.5)
                    HStack(alignment: .top, spacing: 12) {
                        ForEach(notes.prefix(2)) { note in
                            AgentNoteCell(note: note, move: snapshot.story?.agents.first { $0.name == note.agent }?.day)
                        }
                    }
                }
                AnalysisFooter(reading: reading)
            }
        } else {
            MacroEmptyView(reading: reading)
        }
    }
}

struct AgentNoteCell: View {
    let note: MacroSnapshot.AgentNote
    let move: MacroSnapshot.Move?

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(note.agent).font(.system(size: 10.5, weight: .semibold))
                MoveArrow(move: move, size: 9)
                Text(note.move).font(.system(size: 10.5, weight: .medium)).lineLimit(1)
            }
            Text(note.why)
                .font(.system(size: 9.5))
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct AnalysisFooter: View {
    let reading: MacroReading

    var body: some View {
        if reading.staleNote != nil {
            MacroFooter(reading: reading)
        } else {
            Text("点开看完整分析 · \(reading.updatedText)")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundStyle(.tertiary)
                .lineLimit(1)
        }
    }
}

enum MacroSample {
    /// Placeholder data for the widget gallery when no snapshot exists yet.
    static let reading: MacroReading = {
        func agent(_ id: String, _ name: String, _ state: String, _ arrow: Int, _ text: String) -> String {
            """
            {"id":"\(id)","name":"\(name)","mechanism":"","state":"\(state)",
             "metric":{"name":"","value":0,"unit":""},
             "day":{"arrow":\(arrow),"text":"\(text)","change":0,"z":0},
             "week":{"arrow":\(arrow),"text":"\(text)","change":0,"z":0}}
            """
        }
        let agents = [
            agent("household", "家庭", "利率偏紧，压抑消费", -1, "更愿消费"),
            agent("firm", "厂商", "提价压力", 2, "提价意愿增强"),
            agent("finance", "金融", "净值偏低，杠杆偏高", 0, "基本不变"),
            agent("central_bank", "央行", "比规则更紧", -1, "相对规则放松"),
            agent("government", "外需", "外生需求偏弱", 1, "需求走强"),
            agent("supply", "供给", "生产率增长低于趋势", -2, "生产率放慢"),
            agent("anchors", "长期锚", "通胀目标 2.41%，自然利率 1.18%", 0, "基本不变"),
        ].joined(separator: ",")
        let json = """
        {"as_of":"2026-11-25","generated_at":"2026-11-25T10:31:00",
         "quarter":{"current":"2026Q4","progress":0.6},
         "compare":{"day":null,"week":null},"watchlist":[],
         "brief":{"headline":"成本推动冲击主导，厂商提价意愿增强","detail":"","source":"sample"},
         "story":{"position":{"reading":"经济偏冷","output_gap":-5.6,"steady":[]},
                  "agents":[\(agents)],
                  "driver":{"day":{"group":"price_markup","name":"成本推动","full_name":"价格加成（成本推动）",
                                   "effects":[{"name":"通胀","change":0.7},{"name":"产出缺口","change":-0.13}]},
                            "week":null}}}
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let snap = try? decoder.decode(MacroSnapshot.self, from: Data(json.utf8))
        return MacroReading(snapshot: snap, status: nil, loadError: nil,
                            now: MacroFormat.day("2026-11-25") ?? Date())
    }()
}
