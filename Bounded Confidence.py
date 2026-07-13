import numpy as np
import pandas as pd

import random
import sys

import mesa
from mesa.space import CellAgent, OrthogonalMooreGrid

import seaborn as sns
import matplotlib.pyplot as plt
from mesa.visualization import SolaraViz, SpaceRenderer, Slider, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle


# エージェントの設定
class Agent(CellAgent):
    def __init__(self, model, cell, influence, confidence_interval):
        super().__init__(model)
        self.cell = cell

        self.influence = influence
        self.confidence_interval = confidence_interval
        self.opinion = random.uniform(-1.0, 1.0)

    def Biased_assimilation(self):
        cell_mates = [agent for a in self.cell.agents if a is not self]
        # 意見の違いが cofidence_interval よりも大きいエージェントは影響力を持たない
        other_agent = self.random.choice(cell_mates)
        if abs(other_agent.opinion - self.opinion) < self.confidence_interval:
            self.opinion += self.influence * (other_agent.opinion - self.opinion)
            other_agent.opinion += self.influence * (self.opinion - other_agent.opinion)

# モデルの設定
class Bounded_Confidence_Model(mesa.Model):
    def __init__(self, n, width, height, influence, confidence_interval, seed=None):
        super().__init__(seed=seed)

        # モデルのパラメーター
        self.influence = influence
        self.confidence_interval = confidence_interval
        self.width = width
        self.height = height

        # エージェントの生成
        self.num_agents = n
        self.grid = OrthogonalMooreGrid((width, height), torus=True, random=self.random)

        Agent.create_agents(
            model = self,
            n = self.num_agents,
            cell = self.random.choices(self.grid.all_cells.cells, k=self.num_agents),
            influence = self.influence,
            confidence_interval = self.confidence_interval)

        # データの収集設定
        self.datacollector = DataCollector(
            model_reporters={"Mean_Opinion": lambda mdl : np.mean([agt.opinion for agt in mdl.agents])},
            agent_reporters={"Opinion": "opinion"})
        self.datacollector.collect(self)

    def step(self):
        self.agents.shuffle_do("Biased_assimilation")
        self.datacollector.collect(self)

n = 100
width = 10
height = 10
influence = 0.4
confidence_interval = 0.5 

model = Bounded_Confidence_Model(n, width, height, influence, confidence_interval)
model.run_for(100)
opinion = model.datacollector.get_model_vars_dataframe()
print(opinion.head())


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