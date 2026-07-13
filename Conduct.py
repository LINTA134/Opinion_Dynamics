import numpy as np
import pandas as pd
import mesa

import Bounded_Confidence as bd

# Parameter Sweeping
if __name__ == "__main__":

    # 探索するパラメーターの設定
    params = {
        "n": [100],
        "influence": [0.4],
        "confidence_interval": [0.25, 0.5, 0.75]
        }

    print("パラメーター・スイーピングを開始します...")
    # Parameter Sweeping の実行
    result = mesa.batch_run(
        bd.Bounded_Confidence_Model,
        parameters=params,
        iterations=3,
        max_steps=10,
        number_processes=None,
        # 最終ステップのみ記録
        data_collection_period=-1,
        display_progress=True)
    
    df = pd.DataFrame(result)
    folder_path = "/Users/さくめい/OneDrive/ドキュメント/プログラミング/Opinion_Dynamics/Result/"
    result_path = folder_path + "batch_run_results.csv"
    df.to_csv(result_path, index=False)