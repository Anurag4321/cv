import subprocess
import json


class MotionRefinementLLM:
    def __init__(self, model="llama3"):
        self.model = model

    def _run_ollama(self, prompt: str) -> str:
        result = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            errors="ignore"
        )
        return result.stdout.strip()

    def refine(self, timeline_data):

        structured = json.dumps(timeline_data, indent=2)

        prompt = f"""
You are analyzing structured human motion data.

Each entry represents a 1-second window of motion classification
and motion statistics derived from pose tracking.

Timeline Data:
{structured}

Tasks:
1. Identify the dominant overall action.
2. Provide one natural sentence summarizing the full sequence.
3. Estimate confidence between 0 and 1.

Return ONLY valid JSON in this format:
{{
  "dominant_action": "...",
  "summary": "...",
  "confidence": 0.0
}}

Do not add extra commentary.
"""

        output = self._run_ollama(prompt)

        try:
            return json.loads(output)
        except:
            return {
                "dominant_action": "UNKNOWN",
                "summary": output,
                "confidence": 0.5
            }
