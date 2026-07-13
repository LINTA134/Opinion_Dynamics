import numpy as np
import pandas as pd
import os

import random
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
    def __init__(self, influence, confidence_interval, n=100, seed=None):
        super().__init__(seed=seed)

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
        
        agent_opinion = self.datacollector.get_agent_vars_dataframe()
        agent_opinion = agent_opinion.reset_index()

        # もしフォルダーが無ければ、それを作成する。
        self.folder_path = folder_path
        if folder_path and not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # プロットを作成して、保存する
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

            # plot を保存する。
            plot_filename = "agent_opinion.png"
            plot_path = os.path.join(self.folder_path, plot_filename) if self.folder_path else plot_filename
            plt.savefig(plot_path, dpi=600, bbox_inches="tight")
        
        # 結果を保存する
        if result == True:
            agent_filename = "agent_opinion.csv"
            agent_data_path = os.path.join(folder_path, agent_filename) if folder_path else agent_filename
            agent_opinion.to_csv(agent_data_path, index=False)

if __name__ == "__main__":
    influence = 0.4
    confidence_interval = 0.5 
    folder_path = "/Users/さくめい/OneDrive/ドキュメント/プログラミング/Opinion_Dynamics/Result/"

    model = Bounded_Confidence_Model(influence, confidence_interval)
    model.run_for(100)
    model.get_result(folder_path)