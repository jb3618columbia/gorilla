import os
from typing import Any

from bfcl_eval.model_handler.api_inference.openai_completion import (
    OpenAICompletionsHandler,
)
from overrides import override


class BBQVLLMOpenAICompletionsHandler(OpenAICompletionsHandler):
    TOOL_FORMAT_ALIASES = {
        "desv32": "dsv32",
    }
    SUPPORTED_TOOL_FORMATS = {
        "default",
        "qwen3",
        "minimax",
        "glm",
        "dsv32",
        "gptoss",
        "python",
    }
    SUPPORTED_TOOL_PRESENTATION_FORMATS = {"json", "xml", "markdown"}
    SUPPORTED_TOOL_CALL_FORMATS = {"json", "xml", "xml_typed"}
    SUPPORTED_REASONING_EFFORTS = {"high", "medium", "low"}
    SUPPORTED_TOOL_CHOICES = {"auto", "required"}

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)

        served_model_name = kwargs.get("served_model_name") or os.getenv(
            "BFCL_SERVED_MODEL_NAME"
        )
        if served_model_name:
            self.model_name = served_model_name

        requested_tool_format = (
            kwargs.get("tool_format")
            or os.getenv("BFCL_TOOL_FORMAT")
            or "default"
        ).strip().lower()
        self.tool_format = self.TOOL_FORMAT_ALIASES.get(
            requested_tool_format, requested_tool_format
        )

        self.tool_presentation_format = (
            kwargs.get("tool_presentation_format")
            or os.getenv("BFCL_TOOL_PRESENTATION_FORMAT")
        )
        if self.tool_presentation_format:
            self.tool_presentation_format = self.tool_presentation_format.strip().lower()
            if self.tool_presentation_format not in self.SUPPORTED_TOOL_PRESENTATION_FORMATS:
                raise ValueError(
                    f"Unsupported BBQ tool_presentation_format '{self.tool_presentation_format}'. "
                    f"Supported values: {sorted(self.SUPPORTED_TOOL_PRESENTATION_FORMATS)}"
                )

        self.tool_call_format = (
            kwargs.get("tool_call_format")
            or os.getenv("BFCL_TOOL_CALL_FORMAT")
        )
        if self.tool_call_format:
            self.tool_call_format = self.tool_call_format.strip().lower()
            if self.tool_call_format not in self.SUPPORTED_TOOL_CALL_FORMATS:
                raise ValueError(
                    f"Unsupported BBQ tool_call_format '{self.tool_call_format}'. "
                    f"Supported values: {sorted(self.SUPPORTED_TOOL_CALL_FORMATS)}"
                )

        self.reasoning_effort = (
            kwargs.get("reasoning_effort")
            or os.getenv("BFCL_REASONING_EFFORT")
            or "high"
        ).strip().lower()
        self.tool_choice = (
            kwargs.get("tool_choice") or os.getenv("BFCL_TOOL_CHOICE") or "auto"
        ).strip().lower()

        if self.tool_format not in self.SUPPORTED_TOOL_FORMATS:
            supported_tool_formats = sorted(
                self.SUPPORTED_TOOL_FORMATS | self.TOOL_FORMAT_ALIASES.keys()
            )
            raise ValueError(
                f"Unsupported BBQ tool_format '{self.tool_format}'. "
                f"Supported values: {supported_tool_formats}"
            )
        if self.reasoning_effort not in self.SUPPORTED_REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported BBQ reasoning_effort '{self.reasoning_effort}'. "
                f"Supported values: {sorted(self.SUPPORTED_REASONING_EFFORTS)}"
            )
        if self.tool_choice not in self.SUPPORTED_TOOL_CHOICES:
            raise ValueError(
                f"Unsupported BBQ tool_choice '{self.tool_choice}'. "
                f"Supported values: {sorted(self.SUPPORTED_TOOL_CHOICES)}"
            )

    @override
    def add_first_turn_message_FC(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        # Pre-existing assistant messages in test data lack reasoning_content.
        # Inject a placeholder so the strict jinja template doesn't raise.
        for msg in first_turn_message:
            if msg.get("role") == "assistant" and "reasoning_content" not in msg:
                msg["reasoning_content"] = ""
        return super().add_first_turn_message_FC(inference_data, first_turn_message)

    @override
    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        chat_template_kwargs = {"reasoning_effort": self.reasoning_effort}
        # distinguish between the latest chat template (which passes tool_presentation_format and tool_call_format separately) and older ones (which only pass tool_format)
        if self.tool_presentation_format or self.tool_call_format:
            chat_template_kwargs["tool_presentation_format"] = self.tool_presentation_format
            chat_template_kwargs["tool_call_format"] = self.tool_call_format
        else:
            chat_template_kwargs["tool_format"] = self.tool_format
        extra_body = {"chat_template_kwargs": chat_template_kwargs}
        inference_data["inference_input_log"] = {
            "message": repr(message),
            "tools": tools,
            "tool_choice": self.tool_choice,
            "extra_body": extra_body,
        }

        kwargs = {
            "messages": message,
            "model": self.model_name,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "store": False,
            "extra_body": extra_body,
        }

        if len(tools) > 0:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = self.tool_choice

        return self.generate_with_backoff(**kwargs)

    @override
    def _parse_query_response_FC(self, api_response: Any) -> dict:
        response_data = super()._parse_query_response_FC(api_response)
        self._add_vllm_reasoning_content_if_available(api_response, response_data)
        return response_data

    @staticmethod
    def _add_vllm_reasoning_content_if_available(
        api_response: Any, response_data: dict
    ) -> None:
        message = api_response.choices[0].message
        reasoning_content = getattr(message, "reasoning_content", None) or getattr(
            message, "reasoning", None
        )
        reasoning_content = reasoning_content or ""
        response_data["reasoning_content"] = reasoning_content

        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": message.content,
                "reasoning_content": reasoning_content,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": tool_call.type,
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in tool_calls
                ],
            }
        else:
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": message.content,
                "reasoning_content": reasoning_content,
            }
