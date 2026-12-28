"""Model-agnostic LP Modeling Agent with multimodal (text + image) and self-validation loop."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from agnostic_agent.config import LLMConfig
from agnostic_agent.llm_client import BaseLLMClient, create_llm_client
from core.formatter import format_lp_markdown
from core.media import ImageInput, build_multimodal_content, load_image_input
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


class AgnosticLPAgent:
    """Iterative LP modeling agent decoupled from any specific LLM provider."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: BaseLLMClient | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.client = client or create_llm_client(self.config)

    def _call_modeler(
        self, user_prompt: str, images: list[ImageInput] | None = None
    ) -> LPModel:
        raw = self.client.chat(
            messages=[
                {"role": "system", "content": MODELER_SYSTEM_PROMPT},
                {"role": "user", "content": build_multimodal_content(user_prompt, images)},
            ],
            temperature=self.config.temperature,
            json_mode=True,
        )
        return parse_pydantic_json(raw, LPModel)

    def _call_reviewer(
        self,
        problem_text: str,
        model: LPModel,
        images: list[ImageInput] | None = None,
    ) -> ValidationReport:
        review_prompt = build_review_prompt(
            problem_text, model, has_images=bool(images)
        )
        raw = self.client.chat(
            messages=[
                {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
                {"role": "user", "content": build_multimodal_content(review_prompt, images)},
            ],
            temperature=0.0,
            json_mode=True,
        )
        return parse_pydantic_json(raw, ValidationReport)

    def model_problem(
        self,
        problem_text: str = "",
        *,
        image_paths: Sequence[str | Path] | None = None,
        verbose: bool = False,
    ) -> AgentResult:
        """Run the full modeling -> validation -> refinement loop on text and/or image(s)."""
        images = [load_image_input(p) for p in (image_paths or [])]
        if not problem_text.strip() and not images:
            raise ValueError("Provide at least `problem_text` or one image in `image_paths`.")

        if verbose:
            img_info = f" | Images={len(images)}" if images else ""
            print(
                f"[AgnosticAgent] Provider={self.config.provider} | "
                f"Model={self.config.model}{img_info}"
            )
            print("[AgnosticAgent] Iteration 1: Generating initial LP model...")

        lp_model = self._call_modeler(
            build_modeling_prompt(problem_text, has_images=bool(images)),
            images=images,
        )
        iterations = 1

        while True:
            det_report = validate_lp_model(lp_model)
            llm_report = self._call_reviewer(problem_text, lp_model, images=images)
            combined_report = merge_validation_reports(det_report, llm_report)

            if verbose:
                status = "VALID" if combined_report.is_valid else "NEEDS REFINEMENT"
                print(
                    f"[AgnosticAgent] Iteration {iterations} validation: {status} "
                    f"({len(combined_report.issues)} issue(s))"
                )

            if combined_report.is_valid or iterations >= self.config.max_iterations:
                break

            iterations += 1
            if verbose:
                print(f"[AgnosticAgent] Iteration {iterations}: Refining LP model...")
            lp_model = self._call_modeler(
                build_refinement_prompt(
                    problem_text, lp_model, combined_report, has_images=bool(images)
                ),
                images=images,
            )

        markdown = format_lp_markdown(lp_model, combined_report)
        return AgentResult(
            model=lp_model,
            validation=combined_report,
            markdown=markdown,
            iterations=iterations,
            provider=self.config.provider,
            model_name=self.config.model,
        )
