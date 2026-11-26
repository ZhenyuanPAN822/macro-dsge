#!/bin/bash
# Install, remove, trigger or inspect the daily launchd job.
#   scripts/schedule.sh install | uninstall | run | status | render (print the filled-in plist)
set -euo pipefail
LABEL=com.zane.macro-dsge.daily
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/launchd/$LABEL.plist"
DEST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"

# The checked-in plist is a template: fill in this checkout's path and uv's location.
render() {
  local uv
  uv="$(command -v uv || true)"
  [ -n "$uv" ] || { echo "找不到 uv：先 brew install uv" >&2; exit 1; }
  case "$ROOT$uv" in *"#"*|*"&"*) echo "路径里不能有 # 或 &：$ROOT $uv" >&2; exit 1 ;; esac
  sed -e "s#__ROOT__#$ROOT#g" -e "s#__UVDIR__#$(dirname "$uv")#g" -e "s#__UV__#$uv#g" "$SRC"
}

case "${1:-status}" in
  render)
    render
    ;;
  install)
    mkdir -p "$ROOT/logs" "$HOME/Library/LaunchAgents"
    TMP="$(mktemp)"
    render > "$TMP"
    plutil -lint "$TMP" >/dev/null
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    mv "$TMP" "$DEST"
    chmod 644 "$DEST"
    launchctl bootstrap "$DOMAIN" "$DEST"
    echo "已安装 $DEST：现在先跑一次，之后每天 06:30、10:30（纽约时间）和每次登录时运行。"
    ;;
  uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$DEST"
    echo "已停用并移除 $LABEL；data/ 和 output/ 原样保留。"
    ;;
  run)
    launchctl kickstart -k "$DOMAIN/$LABEL"
    echo "已触发一次运行，结果见 output/status.json 和 logs/daily.log。"
    ;;
  status)
    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "^\s*(state|runs|last exit code) =" || echo "未安装"
    cat "$ROOT/output/status.json" 2>/dev/null || true
    ;;
  *)
    echo "用法：$0 install|uninstall|run|status|render" >&2
    exit 2
    ;;
esac
