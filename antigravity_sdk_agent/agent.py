"""LP Modeling Agent powered by the Google Antigravity Python SDK (`google-antigravity`)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv

from core.formatter import format_lp_markdown
from core.parsing import parse_pydantic_json
from core.prompts import (
    MODELER_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
    build_modeling_prompt,
    build_refinement_prompt,
    build_review_prompt,
)
from core.schemas import AgentResult, LPModel, ValidationReport
from core.validator import merge_validation_reports, validate_lp_model

AGENT_DIR = Path(__file__).resolve().parent


class AntigravitySDKLPAgent:
    """LP modeling agent using `google-antigravity` SDK (`Agent` + `LocalAgentConfig`)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_iterations: int = 3,
        env_file: str | None = None,
    ) -> None:
        default_env = AGENT_DIR / ".env"
        load_dotenv(dotenv_path=env_file or default_env, override=False)
        self.model_name = model or os.getenv("ANTIGRAVITY_MODEL", "gemini-3.1-flash-lite")
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("LLM_API_KEY", "").strip()
        )
        self.max_iterations = max_iterations

    def _import_sdk(self):
        try:
            from google.antigravity import Agent, LocalAgentConfig
        except ImportError as exc:
            raise ImportError(
                "The `google-antigravity` package is required for AntigravitySDKLPAgent. "
                "Install it with: pip install google-antigravity"
            ) from exc
        return Agent, LocalAgentConfig

    def _build_config(self, system_instructions: str):
        _, LocalAgentConfig = self._import_sdk()
        if not self.api_key:
            raise ValueError(
                "Missing GEMINI_API_KEY. Set GEMINI_API_KEY in antigravity_sdk_agent/.env or environment."
            )

        return LocalAgentConfig(
            model=self.model_name,
            api_key=self.api_key,
            system_instructions=system_instructions,
        )

    async def _run_single_turn(self, system_instructions: str, prompt: str) -> str:
        Agent, _ = self._import_sdk()
        config = self._build_config(system_instructions)
        async with Agent(config) as agent:
            response = await agent.chat(prompt)
            if hasattr(response, "text"):
                return await response.text()
            chunks: list[str] = []
            async for token in response:
                chunks.append(token)
            return "".join(chunks)

    async def model_problem_async(
        self, problem_text: str, *, verbose: bool = False
    ) -> AgentResult:
        """Async modeling -> validation -> refinement loop using Antigravity SDK."""
        if verbose:
            print(f"[AntigravitySDKAgent] Model={self.model_name}")
            print("[AntigravitySDKAgent] Iteration 1: Generating initial LP model...")

        raw_model = await self._run_single_turn(
            MODELER_SYSTEM_PROMPT, build_modeling_prompt(problem_text)
        )
        lp_model = parse_pydantic_json(raw_model, LPModel)
        iterations = 1

        while True:
            det_report = validate_lp_model(lp_model)
            raw_review = await self._run_single_turn(
                REVIEWER_SYSTEM_PROMPT, build_review_prompt(problem_text, lp_model)
            )
            llm_report = parse_pydantic_json(raw_review, ValidationReport)
            combined_report = merge_validation_reports(det_report, llm_report)

            if verbose:
                status = "VALID" if combined_report.is_valid else "NEEDS REFINEMENT"
                print(
                    f"[AntigravitySDKAgent] Iteration {iterations} validation: {status} "
                    f"({len(combined_report.issues)} issue(s))"
                )

            if combined_report.is_valid or iterations >= self.max_iterations:
                break

            iterations += 1
            if verbose:
                print(f"[AntigravitySDKAgent] Iteration {iterations}: Refining LP model...")
            raw_refined = await self._run_single_turn(
                MODELER_SYSTEM_PROMPT,
                build_refinement_prompt(problem_text, lp_model, combined_report),
            )
            lp_model = parse_pydantic_json(raw_refined, LPModel)

        markdown = format_lp_markdown(lp_model, combined_report)
        return AgentResult(
            model=lp_model,
            validation=combined_report,
            markdown=markdown,
            iterations=iterations,
            provider="antigravity_sdk",
            model_name=self.model_name,
        )

    def model_problem(self, problem_text: str, *, verbose: bool = False) -> AgentResult:
        """Synchronous wrapper around `model_problem_async`."""
        return asyncio.run(self.model_problem_async(problem_text, verbose=verbose))
