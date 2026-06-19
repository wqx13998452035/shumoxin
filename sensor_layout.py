from __future__ import annotations

from src.sensor_layout import save_sensor_layout_outputs


def main() -> None:
    """单独算一下传感器敏感度和组合打分。"""
    result = save_sensor_layout_outputs()
    meta = result["meta"]
    print(f"综合评分最高组合: {meta['best_layout']}")
    print(f"推荐组合排名: {meta['recommended_layout_rank']}")
    print("输出文件:")
    for path in result["output_files"]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
