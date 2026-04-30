import ast
import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Any

from bfcl_eval.constants.enums import ReturnFormat
from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import ast_parse, convert_to_function_call
from overrides import override


class BBQFCHandler(OSSHandler):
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
    SUPPORTED_REASONING_EFFORTS = {"high", "medium", "low"}

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        dtype="bfloat16",
        **kwargs,
    ) -> None:
        super().__init__(
            model_name,
            temperature,
            registry_name,
            is_fc_model,
            dtype=dtype,
            **kwargs,
        )
        self.model_name_huggingface = model_name
        requested_tool_format = (
            kwargs.get("tool_format")
            or os.getenv("BFCL_TOOL_FORMAT")
            or "default"
        ).strip().lower()
        self.tool_format = self.TOOL_FORMAT_ALIASES.get(
            requested_tool_format, requested_tool_format
        )
        self.reasoning_effort = (
            kwargs.get("reasoning_effort")
            or os.getenv("BFCL_REASONING_EFFORT")
            or "high"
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

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        tool_calls = self._extract_tool_calls(result)
        if type(tool_calls) != list or any(type(item) != dict for item in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        return [
            {call["name"]: {k: v for k, v in call["arguments"].items()}}
            for call in tool_calls
        ]

    @override
    def decode_execute(self, result, has_tool_call_tag):
        tool_calls = self._extract_tool_calls(result)
        if type(tool_calls) != list or any(type(item) != dict for item in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        return convert_to_function_call(
            [{call["name"]: call["arguments"]} for call in tool_calls]
        )

    @override
    def _format_prompt(self, messages, function):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=function,
            tokenize=False,
            add_generation_prompt=True,
            tool_format=self.tool_format,
            reasoning_effort=self.reasoning_effort,
        )

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        return {"message": [], "function": functions}

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        model_response = api_response.choices[0].text
        cleaned_response, reasoning_content, reasoning_tag = self._split_reasoning(
            model_response
        )
        extracted_tool_calls = self._extract_tool_calls(cleaned_response)

        if len(extracted_tool_calls) > 0:
            model_responses_message_for_chat_history = {
                "role": "assistant",
                "content": "",
                "tool_calls": extracted_tool_calls,
            }
        else:
            model_responses_message_for_chat_history = {
                "role": "assistant",
                "content": cleaned_response,
            }

        if reasoning_content:
            if reasoning_tag in {"think_fast", "think_faster"}:
                model_responses_message_for_chat_history[reasoning_tag] = (
                    reasoning_content
                )
            else:
                model_responses_message_for_chat_history["reasoning_content"] = (
                    reasoning_content
                )

        return {
            "model_responses": cleaned_response,
            "reasoning_content": reasoning_content,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"],
        )
        return inference_data

    @override
    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        for execution_result in execution_results:
            inference_data["message"].append(
                {
                    "role": "tool",
                    "content": execution_result,
                }
            )

        return inference_data

    def _extract_tool_calls(self, input_string):
        if not input_string:
            return []

        if self.tool_format == "minimax" or self.tool_format == "dsv32":
            return self._extract_invoke_tool_calls(input_string)

        tool_call_blocks = re.findall(
            r"<tool_call>\s*(.*?)\s*</tool_call>",
            input_string,
            re.DOTALL,
        )
        if not tool_call_blocks:
            return []

        result = []
        for block in tool_call_blocks:
            parsed_calls = self._parse_tool_call_block(block.strip())
            result.extend(parsed_calls)
        return result

    def _parse_tool_call_block(self, block: str) -> list[dict]:
        if self.tool_format == "qwen3":
            return self._parse_qwen3_tool_call(block)
        if self.tool_format == "glm":
            return self._parse_glm_tool_call(block)
        if self.tool_format == "gptoss":
            return self._parse_gptoss_tool_call(block)
        if self.tool_format == "python":
            return self._parse_python_tool_call(block)
        return self._parse_default_tool_call(block)

    def _parse_default_tool_call(self, block: str) -> list[dict]:
        try:
            item = json.loads(block)
        except json.JSONDecodeError:
            return []

        if not isinstance(item, dict) or "name" not in item:
            return []

        return [
            {
                "name": item["name"],
                "arguments": self._coerce_arguments(item.get("arguments", {})),
            }
        ]

    def _parse_qwen3_tool_call(self, block: str) -> list[dict]:
        function_match = re.search(
            r"<function=([^>\s]+)>\s*(.*?)\s*</function>",
            block,
            re.DOTALL,
        )
        if not function_match:
            return []

        function_name = function_match.group(1).strip()
        function_body = function_match.group(2)
        arguments = {}
        for parameter_name, raw_value in re.findall(
            r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
            function_body,
            re.DOTALL,
        ):
            arguments[parameter_name.strip()] = self._coerce_value(raw_value.strip())

        return [{"name": function_name, "arguments": arguments}]

    def _extract_invoke_tool_calls(self, input_string: str) -> list[dict]:
        match = re.search(r"<tool_calls>\s*(.*?)\s*</tool_calls>", input_string, re.DOTALL)
        if not match:
            return []

        body = match.group(1)
        try:
            root = ET.fromstring(f"<tool_calls>{body}</tool_calls>")
            return [self._parse_invoke_element(invoke) for invoke in root.findall("invoke")]
        except ET.ParseError:
            return self._parse_invoke_tool_calls_with_regex(body)

    def _parse_invoke_element(self, invoke: ET.Element) -> dict:
        arguments = {}
        for parameter in invoke.findall("parameter"):
            parameter_name = parameter.attrib["name"]
            raw_value = (parameter.text or "").strip()
            if parameter.attrib.get("string") == "true":
                arguments[parameter_name] = raw_value
            else:
                arguments[parameter_name] = self._coerce_value(raw_value)

        return {
            "name": invoke.attrib["name"],
            "arguments": arguments,
        }

    def _parse_invoke_tool_calls_with_regex(self, body: str) -> list[dict]:
        result = []
        for function_name, function_body in re.findall(
            r"<invoke\s+name=\"([^\"]+)\">\s*(.*?)\s*</invoke>",
            body,
            re.DOTALL,
        ):
            arguments = {}
            for attr_text, raw_value in re.findall(
                r"<parameter\s+([^>]*)>\s*(.*?)\s*</parameter>",
                function_body,
                re.DOTALL,
            ):
                name_match = re.search(r'name="([^"]+)"', attr_text)
                if not name_match:
                    continue
                parameter_name = name_match.group(1)
                if re.search(r'string="true"', attr_text):
                    arguments[parameter_name] = raw_value.strip()
                else:
                    arguments[parameter_name] = self._coerce_value(raw_value.strip())

            result.append({"name": function_name, "arguments": arguments})

        return result

    def _parse_glm_tool_call(self, block: str) -> list[dict]:
        name_match = re.match(r"\s*([^<\s]+)", block)
        if not name_match:
            return []

        arguments = {}
        for key, raw_value in re.findall(
            r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
            block,
            re.DOTALL,
        ):
            arguments[key.strip()] = self._coerce_value(raw_value.strip())

        return [{"name": name_match.group(1).strip(), "arguments": arguments}]

    def _parse_gptoss_tool_call(self, block: str) -> list[dict]:
        match = re.match(
            r"to=functions\.([^\s]+)\s+json\s*(.*)",
            block,
            re.DOTALL,
        )
        if not match:
            return []

        function_name = match.group(1).strip()
        arguments = self._coerce_arguments(match.group(2).strip())
        return [{"name": function_name, "arguments": arguments}]

    def _parse_python_tool_call(self, block: str) -> list[dict]:
        try:
            parsed_calls = ast_parse(block.strip(), ReturnFormat.PYTHON)
        except Exception:
            return []

        result = []
        for parsed_call in parsed_calls:
            function_name = list(parsed_call.keys())[0]
            result.append(
                {
                    "name": function_name,
                    "arguments": self._coerce_arguments(parsed_call[function_name]),
                }
            )
        return result

    @staticmethod
    def _coerce_arguments(value):
        if isinstance(value, dict):
            return value
        if value is None:
            return {}
        if isinstance(value, str):
            parsed_value = BBQFCHandler._coerce_value(value)
            if isinstance(parsed_value, dict):
                return parsed_value
        return {}

    @staticmethod
    def _coerce_value(value: str):
        if not isinstance(value, str):
            return value

        stripped = value.strip()
        if stripped == "":
            return ""

        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(stripped)
            except Exception:
                pass
        return stripped

    @staticmethod
    def _split_reasoning(model_response: str) -> tuple[str, str, str]:
        for tag in ("think", "think_fast", "think_faster"):
            closing_tag = f"</{tag}>"
            if closing_tag in model_response:
                reasoning_content, cleaned_response = model_response.split(
                    closing_tag,
                    1,
                )
                opening_tag = f"<{tag}>"
                if opening_tag in reasoning_content:
                    reasoning_content = reasoning_content.split(opening_tag, 1)[1]
                return (
                    cleaned_response.lstrip("\n"),
                    reasoning_content.rstrip("\n").lstrip("\n"),
                    tag,
                )

        return model_response, "", ""
