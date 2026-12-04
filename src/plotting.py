"""그림 공통 설정: 한글 글꼴(AppleGothic), 마이너스 기호 깨짐 방지, 저장."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def setup_korean() -> None:
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False     # 수식 마이너스(U+2212) 대신 일반 '-' 사용
    plt.rcParams["figure.dpi"] = 110


def plain_log_axis(ax, axis: str = "y") -> None:
    """로그 축 눈금을 10^-3 같은 수식 표기 대신 0.001 같은 일반 숫자로 쓴다."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"그림 저장: {path}")
