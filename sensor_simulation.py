from __future__ import annotations

from src.sensor_pipeline import run_sensor_layout_optimization


def main() -> None:
    """单独跑问题 4 的传感器方案和 SNR 小实验。"""
    result = run_sensor_layout_optimization()
    print(f"最优单传感器: {result['best_single_sensor']}")
    print(f"最优双传感器: {result['best_two_sensor_layout']}")
    print(f"最优三传感器: {result['best_three_sensor_layout']}")
    print(f"推荐组合排名: {result['recommended_layout_rank']}")
    print(result["robustness_summary"])
    print("输出文件:")
    for path in result["output_files"]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
