"""
projects/d3-react-reflect/src/react_agent.py — ReAct loop with reflection.
"""

import re


class ReActAgent:
    """
    ReAct agent with Thought → Action → Observation cycle + self-reflection.

    Tools: search(query), lookup(entity), finish(answer)
    Max iterations: 8
    Reflection triggers: every 3 iterations or on tool failure
    """

    def __init__(self, model, tokenizer, tools, max_iterations=8,
                 reflection_trigger=3, max_reflections=2, do_sample=True):
        self.model = model
        self.tokenizer = tokenizer
        self.tools = tools
        self.max_iterations = max_iterations
        self.reflection_trigger = reflection_trigger
        self.max_reflections = max_reflections
        self.do_sample = do_sample

    def run(self, question):
        """
        Run ReAct loop on a question.

        Returns: dict with answer, trace, n_iterations, n_reflections
        """
        trace = []
        context = f"Question: {question}\n\n"
        n_reflections = 0

        for i in range(self.max_iterations):
            # Generate Thought + Action
            prompt = context + self._build_react_prompt(trace)
            output = self._generate(prompt)

            # Parse action
            action_match = re.search(r"Action:\s*(\w+)\[(.+?)\]", output)
            if not action_match:
                trace.append({"thought": output, "action": None, "observation": "Could not parse action."})
                continue

            tool_name = action_match.group(1)
            tool_arg = action_match.group(2)

            # Execute tool
            if tool_name in self.tools:
                observation = self.tools[tool_name](tool_arg)
            else:
                observation = f"Unknown tool: {tool_name}"

            trace.append({
                "thought": output.split("Action:")[0].strip(),
                "action": f"{tool_name}[{tool_arg}]",
                "observation": observation[:500],
            })

            # Check for finish
            if tool_name == "finish":
                return {
                    "answer": tool_arg,
                    "trace": trace,
                    "n_iterations": i + 1,
                    "n_reflections": n_reflections,
                }

            # Reflection trigger
            if (i + 1) % self.reflection_trigger == 0 and n_reflections < self.max_reflections:
                reflection = self._reflect(question, trace)
                trace.append({"reflection": reflection})
                context += f"\nReflection: {reflection}\n"
                n_reflections += 1

            context += f"\nThought: {trace[-1]['thought']}\nAction: {trace[-1]['action']}\nObservation: {trace[-1]['observation']}\n"

        # Forced finish
        return {
            "answer": self._extract_final_answer(trace),
            "trace": trace,
            "n_iterations": self.max_iterations,
            "n_reflections": n_reflections,
        }

    def _build_react_prompt(self, trace):
        return (
            "Solve the question using Thought, Action, Observation cycles.\n"
            "Available tools: search[query], lookup[entity], finish[answer]\n\n"
        )

    def _reflect(self, question, trace):
        prompt = (
            f"Question: {question}\n\n"
            f"Trace so far:\n"
        )
        for t in trace:
            if "action" in t:
                prompt += f"  Action: {t['action']}\n  Observation: {t['observation'][:200]}\n"
        prompt += "\nWhat's the next best action? Be brief."

        return self._generate(prompt)[:200]

    def _generate(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if hasattr(self.model, 'device'):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        import torch
        with torch.no_grad():
            gen_kwargs = dict(
                **inputs, max_new_tokens=256,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if self.do_sample:
                gen_kwargs.update(temperature=0.7, top_p=0.95, do_sample=True)
            else:
                gen_kwargs.update(do_sample=False)
            output = self.model.generate(**gen_kwargs)

        return self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

    def _extract_final_answer(self, trace):
        for t in reversed(trace):
            if "action" in t and t["action"] and t["action"].startswith("finish["):
                return t["action"][7:-1]
        return "No answer found"
