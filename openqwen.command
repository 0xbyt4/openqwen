#!/bin/sh
# Double-click this file on a Mac to start openqwen. The first time it asks before it fetches anything.
# From a terminal it takes the same words as `openqwen`: ./openqwen.command --models FOLDER

cd "$(dirname "$0")" || exit 1

end() {
  printf '\n%s\n' "$*"
  [ -t 0 ] && { printf 'Press Return to close this. '; read -r _; }
  exit 1
}

if [ ! -x .venv/bin/openqwen ]; then
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] || end "openqwen needs a Mac with Apple silicon (M1 or later)."
  system=$(sw_vers -productVersion)
  [ "${system%%.*}" -ge 14 ] || end "openqwen needs macOS 14 or later. This Mac has $system."

  PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"
  python=
  if ! command -v uv >/dev/null; then
    for name in python3.12 python3.13 python3.14; do
      command -v "$name" >/dev/null && { python=$name; break; }
    done
    [ -n "$python" ] || end "openqwen needs Python 3.12. Get it from https://www.python.org/downloads/macos/ and start this again. The Python that macOS brings is too old."
  fi

  echo "This is the first start. openqwen needs MLX, mlx-vlm and transformers, and what those need: about 70 packages from"
  echo "pypi.org, 0.8 GB on the disk. They go into the folder .venv beside this file and nowhere else. No model is fetched."
  printf 'Fetch them now? [y/N] '
  read -r answer
  case $answer in [yY]*) ;; *) end "Nothing was fetched." ;; esac

  if [ -n "$python" ]; then
    { "$python" -m venv .venv && .venv/bin/pip install --editable .; } || end "That did not work. The lines above say why. Start this again to try once more."
  else
    uv sync || end "That did not work. The lines above say why. Start this again to try once more."
  fi
fi

.venv/bin/python -m openqwen "$@" || end "openqwen ended with an error. The lines above say why."
