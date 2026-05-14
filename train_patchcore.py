from pathlib import Path

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore


def main():
    # 项目根目录：mvtec_patchcore
    project_root = Path(__file__).resolve().parents[1]

    # 先只跑 bottle 类别，比较快，也适合写报告
    category = "bottle"

    # MVTec AD 数据集路径
    dataset_root = project_root / "datasets" / "MVTecAD"

    # 1. 加载数据集
    # 如果本地没有数据，Anomalib 通常会自动下载和整理
    datamodule = MVTecAD(
        root=dataset_root,
        category=category,
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,   # Windows 下建议先设 0，避免多进程报错
    )

    # 2. 建立 PatchCore 模型
    # wide_resnet50_2 + layer2/layer3 是 PatchCore 常用设置
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )

    # 3. 建立训练引擎
    # PatchCore 本质上不做传统意义的多轮反向传播训练，max_epochs=1 即可
    engine = Engine(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        default_root_dir=project_root / "results",
    )

    # 4. 训练 / 构建正常样本特征库
    engine.fit(model=model, datamodule=datamodule)

    # 5. 测试并输出指标
    test_results = engine.test(model=model, datamodule=datamodule)

    print("\n========== Test Results ==========")
    print(test_results)


if __name__ == "__main__":
    main()