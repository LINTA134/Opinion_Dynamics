import numpy as np
import pandas as pd

import random
import sys

import mesa

import seaborn as sns
import matplotlib.pyplot as plt


# エージェントの設定
class Agent(mesa.Agent):
    def __init__(self, model, influence, confidence_interval):
        super().__init__(model)
        self.influence = influence
        self.confidence_interval = confidence_interval
        self.opinion = random.uniform(-1.0, 1.0)

    def Biased_assimilation(self):
        other_agent = self.random.choice(self.model.agents)
        # 意見の違いが cofidence_interval よりも大きいエージェントは影響力を持たない
        if abs(other_agent.opinion - self.opinion) < self.confidence_interval:
            self.opinion += self.influence * (other_agent.opinion - self.opinion)
            other_agent.opinion += self.influence * (self.opinion - other_agent.opinion)

# モデルの設定
class Bounded_Confidence_Model(mesa.Model):
    def __init__(self, influence, confidence_interval, n=100):
        super().__init__()

        # モデルのパラメーター
        self.influence = influence
        self.confidence_interval = confidence_interval

        # エージェントの生成
        self.num_agents = n

        Agent.create_agents(
            model = self,
            n = self.num_agents,
            influence = self.influence,
            confidence_interval = self.confidence_interval)

        # データの収集設定
        self.datacollector = mesa.DataCollector(
            model_reporters={"Mean_Opinion": lambda mdl : np.mean([agt.opinion for agt in mdl.agents])},
            agent_reporters={"Opinion": "opinion"})
        self.datacollector.collect(self)

    def step(self):
        self.agents.shuffle_do("Biased_assimilation")
        self.datacollector.collect(self)

    def get_result(self, folder_path=None, plot=True, result=True):
        self.folder_path = folder_path
        agent_opinion = self.datacollector.get_agent_vars_dataframe()
        agent_opinion = agent_opinion.reset_index()

        if plot == True:
            plt.figure(figsize=(10, 6))
            sns.lineplot(
            data=agent_opinion, 
            x="Step", 
            y="Opinion", 
            hue="AgentID", 
            legend=False, 
            alpha=0.5)
        
            plt.title("Bounded Confidence Model: Opinion Trajectory", fontsize=14) 
            plt.xlabel("Step", fontsize=12)
            plt.ylabel("Opinion", fontsize=12)
            plt.grid(True, linestyle="--", alpha=0.5)

            if folder_path == None:
                opinion_plot_path = "agent_opinion.png"
            else:
                opinion_plot_path = self.folder_path + "agent_opinion.png"
            plt.savefig(opinion_plot_path, dpi=600, bbox_inches="tight")
        
        if result == True:
            if folder_path == None:
                opinion_data_path = "agent_opinion.csv"
            else:
                opinion_data_path = self.folder_path + "agent_opinion.csv"
            agent_opinion.to_csv(opinion_data_path)


influence = 0.4
confidence_interval = 0.5 
folder_path = "/Users/さくめい/OneDrive/ドキュメント/プログラミング/Opinion_Dynamics/Result/"

model = Bounded_Confidence_Model(influence, confidence_interval)
model.run_for(100)
model.get_result(folder_path)

"""
# Parameter Sweeping
if __name__ == "__main__":

    # 同じ設定で３回繰り返す
    rng = np.random.default_rng(42)
    seed_values = rng.integers(0, sys.maxsize, size=(3,))

    # 探索するパラメーターの設定
    params = {
        "n": 20,
        "width": 10,
        "height": 10,
        "influence": 0.4,
        "confidence_interval": 0.5
        # "confidence_interval": range(0.25, 1.0, 0.25)
        }

    # Parameter Sweeping の実行
    result = mesa.batch_run(
        Bounded_Confidence_Model,
        parameters=params,
        rng=seed_values.tolist(),
        max_steps=1000,
        number_processes=None,
        # 最終ステップのみ記録
        data_collection_period=-1,
        display_progress=True)
"""