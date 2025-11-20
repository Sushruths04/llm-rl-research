"""
projects/d2-web-agent/src/web_env.py — Simplified web environment for agent training.
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class WebPage:
    """Represents a web page."""
    url: str
    title: str
    content: str
    links: list[str]  # URLs on this page
    forms: list[dict]  # Form fields


class WebEnvironment:
    """
    Simplified web environment for RL agent training.

    Actions:
      - goto[url]
      - click[link_text]
      - fill[field_name, value]
      - submit
      - finish[answer]

    Observation: Current page content + URL + available links.
    """

    def __init__(self, pages: dict[str, WebPage], goal: str, max_steps=20):
        self.pages = pages
        self.goal = goal
        self.max_steps = max_steps
        self.current_page = None
        self.step_count = 0
        self.done = False

    def reset(self, start_url=None):
        """Reset environment."""
        start_url = start_url or list(self.pages.keys())[0]
        self.current_page = self.pages[start_url]
        self.step_count = 0
        self.done = False
        return self._get_observation()

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        """
        Execute action and return (observation, reward, done, info).
        """
        self.step_count += 1

        if self.step_count >= self.max_steps:
            self.done = True
            return self._get_observation(), -1.0, True, {"reason": "timeout"}

        # Parse action
        match = re.match(r"(\w+)\[(.+?)\]", action)
        if not match:
            return self._get_observation(), -0.1, False, {"error": "Invalid action"}

        action_type, action_arg = match.group(1), match.group(2)

        if action_type == "goto":
            if action_arg in self.pages:
                self.current_page = self.pages[action_arg]
                reward = 0.0
            else:
                reward = -0.5
        elif action_type == "click":
            # Find link
            found = False
            for link in self.current_page.links:
                if action_arg.lower() in link.lower():
                    if link in self.pages:
                        self.current_page = self.pages[link]
                        found = True
                    break
            reward = 0.0 if found else -0.2
        elif action_type == "fill":
            reward = 0.0  # Form filling
        elif action_type == "submit":
            reward = 0.0
        elif action_type == "finish":
            self.done = True
            # Check if answer matches goal
            reward = 1.0 if self._check_answer(action_arg) else -1.0
        else:
            reward = -0.5

        return self._get_observation(), reward, self.done, {}

    def _get_observation(self) -> str:
        """Get current observation."""
        obs = f"URL: {self.current_page.url}\n"
        obs += f"Title: {self.current_page.title}\n"
        obs += f"Content: {self.current_page.content[:500]}\n"
        obs += f"Links: {', '.join(self.current_page.links[:10])}\n"
        return obs

    def _check_answer(self, answer: str) -> bool:
        """Check if answer satisfies goal."""
        return answer.lower() in self.goal.lower() or self.goal.lower() in answer.lower()
