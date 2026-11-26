// The app window: every watchlist row with its current value, the brief,
// each agent's weekly move and the new data. Re-reads the files every few
// seconds, so it follows the daily job; "立即更新" starts that job now.

import Combine
import SwiftUI
import WidgetKit

/// Holds what the window shows. (A class instead of @State: the Command Line
/// Tools lack SwiftUI's macro plugin, so @State does not compile here.)
final class ReportModel: ObservableObject {
    @Published var reading = MacroStore.load()
    @Published var running = false
    private var startedAt = Date.distantPast
    private var timer: AnyCancellable?

    init() {
        timer = Timer.publish(every: 3, on: .main, in: .common).autoconnect()
            .sink { [weak self] _ in self?.refresh() }
    }

    func refresh() {
        let fresh = MacroStore.load()
        if fresh.snapshot?.generatedAt != reading.snapshot?.generatedAt
            || fresh.status?.lastAttempt != reading.status?.lastAttempt {
            reading = fresh
            running = false
        } else {
            reading.now = Date()
            if running && Date().timeIntervalSince(startedAt) > 300 { running = false }
        }
    }

    /// Start the daily launchd job now; the timer picks up its result.
    func runJob() {
        running = true
        startedAt = Date()
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        task.arguments = ["kickstart", "gui/\(getuid())/com.zane.macro-dsge.daily"]
        try? task.run()
    }
}

struct ReportView: View {
    @ObservedObject var model: ReportModel
    private var reading: MacroReading { model.reading }

    var body: some View {
        ScrollView { content }
            .frame(minWidth: 420, minHeight: 480)
    }

    /// Everything inside the scroll view (also rendered on its own for design checks).
    var content: some View {
        VStack(alignment: .leading, spacing: 18) {
            header
            if let s = reading.snapshot {
                if let story = s.story { dsge(story) }
                briefCard(s)
                table(s)
                markets(s)
                updates(s)
            } else {
                Text(reading.loadError ?? "还没有数据").foregroundStyle(.secondary)
            }
            footer
        }
        .padding(.horizontal, 24)
        .padding(.top, 36)
        .padding(.bottom, 20)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text("宏观日报").font(.system(size: 26, weight: .bold))
                if let s = reading.snapshot {
                    Text("\(MacroFormat.monthDay(s.asOf)) · 当季 \(s.quarter.current) · 季度进度 \(Int((s.quarter.progress * 100).rounded()))%")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
            }
            Spacer()
            Button(model.running ? "更新中…" : "立即更新") { model.runJob() }
                .disabled(model.running)
                .controlSize(.regular)
        }
    }

    /// The model's reading: position vs steady state, the dominant shock, each agent.
    private func dsge(_ story: MacroSnapshot.Story) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(story.position.reading).font(.system(size: 20, weight: .semibold))
                    Text("产出缺口 \(MacroFormat.signed(story.position.outputGap))%（相对潜在水平）")
                        .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                }
                Text("相对稳态增长路径（箭头为本周方向）").font(.caption).foregroundStyle(.tertiary)
                SteadyGrid(steady: story.position.steady)
            }
            VStack(alignment: .leading, spacing: 4) {
                Text("主导冲击（冲击分解）").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                driverLine("今日", story.driver.day)
                driverLine("本周", story.driver.week)
            }
            VStack(alignment: .leading, spacing: 8) {
                Text("各主体在做什么").font(.headline)
                HStack(spacing: 8) {
                    Text("").frame(width: 46)
                    Text("现在").frame(maxWidth: .infinity, alignment: .leading)
                    Text("今日").frame(width: 112, alignment: .leading)
                    Text("本周").frame(width: 30)
                }
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(story.agents) { a in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(a.name).font(.callout.weight(.semibold)).frame(width: 46, alignment: .leading)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(a.state).font(.callout)
                            Text(a.mechanism).font(.caption).foregroundStyle(.tertiary)
                        }
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        MoveLabel(move: a.day, size: 12.5).frame(width: 112, alignment: .leading)
                        MoveArrow(move: a.week, size: 11).frame(width: 30)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func driverLine(_ label: String, _ d: MacroSnapshot.Driver?) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Text(label).font(.callout).foregroundStyle(.secondary).frame(width: 32, alignment: .leading)
            if let d {
                d.effects.reduce(Text(d.fullName).fontWeight(.semibold)) { text, e in
                    text + Text("　\(e.name) ").foregroundColor(.secondary)
                        + Text(MacroFormat.signed(e.change)).foregroundColor(MacroStyle.color(MacroFormat.sign(e.change)))
                }
                .font(.callout.monospacedDigit())
                .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("没有明显的主导冲击").font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    /// The full analysis: what the widget shows in one or two sentences, expanded.
    private func briefCard(_ s: MacroSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 5) {
                Image(systemName: "sparkles")
                Text("今日解读")
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(Color.accentColor)
            Text(s.brief?.headline ?? "—").font(.system(size: 18, weight: .semibold))
            if let d = s.brief?.detail, !d.isEmpty {
                Text(d).font(.system(size: 14, weight: .medium)).fixedSize(horizontal: false, vertical: true)
            }
            if let e = s.brief?.explain, !e.isEmpty {
                Text(e).font(.callout).foregroundStyle(.secondary).lineSpacing(3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let notes = s.brief?.agents, !notes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(notes) { n in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text(n.agent).font(.callout.weight(.semibold)).frame(width: 46, alignment: .leading)
                            MoveArrow(move: s.story?.agents.first { $0.name == n.agent }?.day, size: 11)
                            Text(n.move).font(.callout.weight(.medium))
                            Text(n.why).font(.callout).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(.top, 2)
            }
            if let sources = s.brief?.sources, !sources.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    Text("参考新闻").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    ForEach(sources) { src in
                        VStack(alignment: .leading, spacing: 1) {
                            if let url = URL(string: src.url) {
                                Link(src.title, destination: url).font(.callout)
                            } else {
                                Text(src.title).font(.callout)
                            }
                            Text("\(src.source) · \(MacroFormat.newsTime(src.published, now: Date()))")
                                .font(.caption2).foregroundStyle(.tertiary)
                        }
                    }
                }
                .padding(.top, 2)
            }
            if let b = s.brief {
                Text(b.byDeepSeek
                     ? "由 DeepSeek（\(b.model)）根据模型结果、当天数据发布、市场和新闻撰写，仅供参考。"
                     : "按规则生成（DeepSeek 不可用时的备用说明）。")
                    .font(.caption2).foregroundStyle(.tertiary)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    @ViewBuilder
    private func markets(_ s: MacroSnapshot) -> some View {
        if let markets = s.markets, !markets.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("市场（\(MacroFormat.monthDay(markets[0].date)) 收盘）").font(.headline)
                Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 6) {
                    GridRow {
                        Text("").gridColumnAlignment(.leading)
                        Text("今日"); Text("本周")
                    }
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    ForEach(markets) { m in
                        GridRow {
                            Text(m.name).gridColumnAlignment(.leading)
                            Text(MacroFormat.percent(m.dayPct)).foregroundStyle(MacroStyle.color(MacroFormat.sign(m.dayPct)))
                            Text(MacroFormat.percent(m.weekPct)).foregroundStyle(MacroStyle.color(MacroFormat.sign(m.weekPct)))
                        }
                        .font(.system(size: 13).monospacedDigit())
                    }
                }
            }
        }
    }

    private func table(_ s: MacroSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("模型估计的观测量").font(.headline)
            Text(compareText(s)).font(.caption).foregroundStyle(.secondary)
            Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 9) {
                GridRow {
                    Text("指标").gridColumnAlignment(.leading)
                    Text("现值"); Text("今日"); Text("本周")
                }
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(s.watchlist) { row in
                    GridRow {
                        Text(row.name).gridColumnAlignment(.leading)
                        Text(MacroFormat.value(row)).foregroundStyle(.secondary)
                        ChangeLabel(change: row.changes.day?.change, size: 13)
                        ChangeLabel(change: row.changes.week?.change, size: 13)
                    }
                    .font(.system(size: 13).monospacedDigit())
                }
            }
        }
    }

    @ViewBuilder
    private func agents(_ s: MacroSnapshot) -> some View {
        if let agents = s.agents, !agents.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text("各主体本周").font(.headline)
                ForEach(agents, id: \.name) { a in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(a.name).font(.callout.weight(.medium)).frame(width: 92, alignment: .leading)
                        Text(a.moves?.week ?? a.moves?.day ?? "—").font(.callout).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func updates(_ s: MacroSnapshot) -> some View {
        let day = s.data?.seriesUpdates?.day ?? []
        if !day.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                Text("今日新数据").font(.headline)
                Text(day.map(updateText).joined(separator: "，"))
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 3) {
            if let note = reading.staleNote {
                Label(note, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
            if let st = reading.status {
                Text("上次运行 \(st.lastAttempt.replacingOccurrences(of: "T", with: " "))：\(st.ok ? "成功" : "失败")"
                     + (st.error.map { "（\($0)）" } ?? ""))
            }
            Text("变化单位：百分点。红色为上升，绿色为下降。添加到桌面：右键桌面 → 编辑小组件 → 搜索“宏观”。")
        }
        .font(.caption).foregroundStyle(.tertiary)
    }

    private func compareText(_ s: MacroSnapshot) -> String {
        guard let day = s.compare.day else { return "还没有可比较的快照" }
        var text = "今日 = 较 \(MacroFormat.monthDay(day.asOf))"
        if let week = s.compare.week {
            text += "；本周 = 较 \(MacroFormat.monthDay(week.asOf))"
            if week.days < 7 { text += "（实际 \(week.days) 天）" }
            if week.quarterChanged { text += "，跨季" }
        }
        return text
    }

    private func updateText(_ u: MacroSnapshot.Update) -> String {
        if u.lastObservation != u.previousObservation {
            return "\(u.series) 到 \(u.lastObservation.dropFirst(5))"
        }
        if let a = u.previousValue, let b = u.lastValue {
            return "\(u.series) \(String(format: "%.2f", a))→\(String(format: "%.2f", b))"
        }
        return u.series
    }
}
