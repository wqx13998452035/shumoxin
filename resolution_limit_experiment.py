from __future__ import annotations

from src.resolution_limit import run_resolution_limit_experiment


def main() -> None:
    """运行论文用近邻频率辨识极限实验。"""
    result = run_resolution_limit_experiment()
    print(f"最小可分辨频率间隔: {result['min_resolvable_delta_f']} Hz")
    print(f"结果表格: {result['table']}")
    print(f"结果曲线: {result['figure']}")


if __name__ == "__main__":
    main()
