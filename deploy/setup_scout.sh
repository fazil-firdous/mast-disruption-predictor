#!/usr/bin/env bash
# One-time setup of the literature scout on the research server (re-running it is safe). From the repo folder:
#   bash deploy/setup_scout.sh
# It installs Claude Code if needed, keeps its login token in the private ~/mast-private/.env (never in the repo),
# runs one scout to check that a digest reaches Telegram, and installs an hourly systemd timer.
# To replace the saved token (a wrong paste, or a new one): bash deploy/setup_scout.sh --new-token
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"
ENV_FILE="$HOME/mast-private/.env"
mkdir -p "$HOME/mast-private"; touch "$ENV_FILE"; chmod 600 "$ENV_FILE"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v claude >/dev/null; then
  echo "Installing Claude Code..."
  curl -fsSL https://claude.ai/install.sh | bash
fi
CLAUDE_BIN="$(command -v claude)"
echo "Claude Code: $CLAUDE_BIN ($("$CLAUDE_BIN" --version))"

# --new-token: forget the saved token (a wrong paste, or a token to replace) and log in again
if [ "${1:-}" = "--new-token" ]; then
  sed -i '/^CLAUDE_CODE_OAUTH_TOKEN=/d' "$ENV_FILE"
fi

token_works() {
  CLAUDE_CODE_OAUTH_TOKEN="$1" timeout 120 "$CLAUDE_BIN" -p "Reply with the single word ok." 2>/dev/null | grep -qiE '^[[:space:]]*ok[.!]?[[:space:]]*$'
}

if ! grep -q '^CLAUDE_CODE_OAUTH_TOKEN=' "$ENV_FILE"; then
  echo
  echo "Now log in once. Claude Code prints a link: open it on your phone, approve, and it prints a long token."
  echo "Keep the token secret: paste it only into this terminal, never into a chat."
  "$CLAUDE_BIN" setup-token
  for attempt in 1 2 3; do
    echo
    echo "Paste the token here. It may be printed over two lines: paste both lines, then press Enter on an"
    echo "empty line. Nothing is shown while you paste; it is saved only in $ENV_FILE."
    token=""
    while IFS= read -rs line; do
      [ -z "$line" ] && [ -n "$token" ] && break
      token="$token$line"
    done
    token="$(printf '%s' "$token" | tr -d '[:space:]')"
    echo
    if [[ "$token" != sk-ant-oat* ]] || [ "${#token}" -lt 90 ]; then
      echo "That does not look like a whole token (${#token} characters). Try again."
      continue
    fi
    echo "Checking the token with Claude..."
    if token_works "$token"; then
      echo "CLAUDE_CODE_OAUTH_TOKEN=$token" >> "$ENV_FILE"
      echo "Token works and is saved."
      break
    fi
    echo "Claude did not accept this token. Try again (or run: $CLAUDE_BIN setup-token for a new one)."
  done
  grep -q '^CLAUDE_CODE_OAUTH_TOKEN=' "$ENV_FILE" || { echo "no working token saved; run this script again"; exit 1; }
fi

echo "Running one scout now (a few minutes); its digest should reach Telegram..."
SCOUT_CLAUDE="$CLAUDE_BIN" .venv/bin/python scripts/scout.py --topic 11 || echo "the test run failed: see the Telegram message"

sudo tee /etc/systemd/system/mast-scout.service > /dev/null <<UNIT
[Unit]
Description=MAST literature scout (one run)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=$(id -un)
WorkingDirectory=$APP_DIR
Environment=SCOUT_CLAUDE=$CLAUDE_BIN
Environment=HOME=$HOME
ExecStart=$APP_DIR/.venv/bin/python scripts/scout.py
Nice=10
UNIT

sudo tee /etc/systemd/system/mast-scout.timer > /dev/null <<UNIT
[Unit]
Description=Run the MAST literature scout every hour

[Timer]
OnCalendar=*-*-* *:28:00
RandomizedDelaySec=120
Persistent=true

[Install]
WantedBy=timers.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now mast-scout.timer
echo "Done. The scout runs every hour at about :28 and sends each digest to Telegram."
echo "Next run: $(systemctl list-timers mast-scout.timer --no-legend | awk '{print $1, $2, $3}')"
echo "Logs: journalctl -u mast-scout -n 50    Memory: ~/mast-private/scout/memory.md    Stop: sudo systemctl disable --now mast-scout.timer"
