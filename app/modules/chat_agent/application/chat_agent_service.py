"""Điều phối một câu hỏi: phân loại, rồi trả lời bằng RAG hoặc bằng vòng gọi công cụ dữ liệu."""

import json
import logging
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from app.core.exceptions import ExternalServiceRateLimitError, NotFoundError
from app.modules.chat_agent.application.dto import ResumeAgentCommand, StartAgentCommand
from app.modules.chat_agent.application.instructions import AgentInstructionBuilder
from app.modules.chat_agent.domain.entities import (
    AgentIntent,
    AgentModelReply,
    AgentStep,
    AgentStepStatus,
    AgentToolCall,
    AgentToolResult,
    AgentTurn,
)
from app.modules.chat_agent.domain.financial_answer import FinancialAnswerComposer
from app.modules.chat_agent.domain.financial_facts import FinancialFacts
from app.modules.chat_agent.domain.local_time import VietnamTimeLocalizer
from app.modules.chat_agent.domain.numeric_evidence import NumericEvidence
from app.modules.chat_agent.domain.ports import AgentLlmProvider, AgentTurnRepository
from app.modules.rag.application.dto import AskQuestionCommand
from app.modules.rag.application.use_cases.ask_question import AskQuestion
from app.modules.rag.domain.ports.interaction_repository import InteractionRepository
from app.modules.rag.domain.services.conversation_history import ConversationHistory

logger = logging.getLogger(__name__)


class ChatAgentService:
    """AI service chỉ đề nghị gọi công cụ; Spring Boot kiểm tra quyền và thực thi.

    Lời gọi công cụ không có trong danh sách Spring Boot khai báo, hoặc vượt giới hạn số lượt,
    được trả lỗi ngay tại đây và không bao giờ được chuyển cho Spring Boot.
    """

    UNKNOWN_TOOL_ERROR = "Công cụ không khả dụng cho tài khoản này."
    LIMIT_ERROR = "Đã vượt số lần tra cứu cho một câu hỏi."
    MISSING_RESULT_ERROR = "Không nhận được kết quả tra cứu."
    OVERSIZED_RESULT_ERROR = "Kết quả tra cứu quá lớn, hãy hỏi cụ thể hơn."
    # Câu thay thế phải đọc được độc lập: lịch sử không lưu bảng số liệu, có công cụ không trả bảng.
    UNVERIFIED_ANSWER = {
        "vi": "Mình chưa xác nhận được các con số trong câu trả lời vừa tạo nên không đưa ra "
        "con số cụ thể để tránh sai lệch. Bạn có thể hỏi lại cụ thể hơn, hoặc xem trực tiếp "
        "ở chức năng tương ứng trên hệ thống (ví dụ trang Công nợ, Hóa đơn, Bảng điều khiển).",
        "en": "I could not verify the figures in the answer I generated, so I am not giving "
        "specific numbers to avoid mistakes. Please ask a more specific question, or check the "
        "corresponding page in the system (for example Debts, Bills or the Dashboard).",
    }

    def __init__(
        self,
        llm: AgentLlmProvider,
        turns: AgentTurnRepository,
        interactions: InteractionRepository,
        ask_question: AskQuestion,
        instructions: AgentInstructionBuilder,
        max_rounds: int,
        max_tool_calls: int,
        turn_ttl_seconds: int,
        result_max_chars: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm
        self._turns = turns
        self._interactions = interactions
        self._ask_question = ask_question
        self._instructions = instructions
        self._max_rounds = max_rounds
        self._max_tool_calls = max_tool_calls
        self._turn_ttl = timedelta(seconds=turn_ttl_seconds)
        self._result_max_chars = result_max_chars
        self._clock = clock or (lambda: datetime.now(UTC))
        self._local_time = VietnamTimeLocalizer()

    async def start(self, command: StartAgentCommand) -> AgentStep:
        conversation_id = command.conversation_id or str(uuid4())
        recent = (
            await self._interactions.get_recent_interactions(conversation_id, command.user_id, 3)
            if command.conversation_id
            else []
        )
        history = ConversationHistory(
            recent,
            {tool.name for tool in command.tools},
            {tool.name: tool.authorities for tool in command.tools},
        ).render()
        prompt = (
            f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n{history}\n\nCÂU HỎI HIỆN TẠI: {command.question}"
            if history
            else f"CÂU HỎI: {command.question}"
        )
        intent = await self._classify(prompt)
        if intent != AgentIntent.DATA:
            return await self._answer_with_rag(command, conversation_id, intent)

        turn = AgentTurn(
            turn_id=str(uuid4()),
            user_id=command.user_id,
            conversation_id=conversation_id,
            question=command.question,
            actor_role=command.actor_role,
            response_tone=command.response_tone,
            response_language=command.response_language,
            refusal_message=command.refusal_message,
            tools=command.tools,
            contents=self._llm.start_contents(prompt),
            pending_calls=(),
            local_results=(),
            round=0,
            tool_call_count=0,
            successful_results=0,
        )
        return await self._advance(turn)

    async def resume(self, command: ResumeAgentCommand) -> AgentStep:
        turn = await self._turns.take(command.turn_id, command.user_id)
        if turn is None:
            raise NotFoundError("Lượt hỏi đã hết hạn hoặc không tồn tại, vui lòng hỏi lại.")

        received = {result.id: result for result in command.results}
        local = {result.id: result for result in turn.local_results}
        evidence = NumericEvidence(turn.evidence)
        facts = FinancialFacts(turn.facts)
        ordered: list[AgentToolResult] = []
        for call in turn.pending_calls:
            result = local.get(call.id) or received.get(call.id)
            if result is None or result.name != call.name:
                result = AgentToolResult(call.id, call.name, False, error=self.MISSING_RESULT_ERROR)
            elif result.ok and call.id not in local:
                # Mốc thời gian từ Spring Boot là UTC: đổi sang giờ Việt Nam trước khi model đọc.
                result = replace(result, data=self._local_time.localize(result.data))
            result = self._limit_size(result)
            if result.ok and call.id not in local:
                turn.successful_results += 1
                evidence.add(result.data)
                facts.add(result.data)
            ordered.append(result)
        turn.evidence = evidence.values()
        turn.facts = facts.to_list()
        return await self._continue_with(turn, ordered)

    async def _continue_with(
        self, turn: AgentTurn, results: Sequence[AgentToolResult]
    ) -> AgentStep:
        """Đưa kết quả công cụ cho model rồi sang vòng tiếp theo."""
        turn.contents = self._llm.append_tool_results(turn.contents, results)
        turn.pending_calls = ()
        turn.local_results = ()
        turn.round += 1
        return await self._advance(turn)

    async def _advance(self, turn: AgentTurn) -> AgentStep:
        allow_tools = (
            bool(turn.tools)
            and turn.round < self._max_rounds
            and turn.tool_call_count < self._max_tool_calls
        )
        reply = await self._llm.generate(
            turn.contents,
            turn.tools,
            self._instructions.build(turn.actor_role, turn.response_tone, turn.response_language),
            allow_tools,
        )
        turn.contents = reply.contents
        if allow_tools and reply.tool_calls:
            return await self._request_tools(turn, reply)
        return await self._finish(turn, reply.text)

    async def _request_tools(self, turn: AgentTurn, reply: AgentModelReply) -> AgentStep:
        declared = {tool.name for tool in turn.tools}
        forwarded: list[AgentToolCall] = []
        local_results: list[AgentToolResult] = []
        for call in reply.tool_calls:
            if call.name not in declared:
                local_results.append(
                    AgentToolResult(call.id, call.name, False, error=self.UNKNOWN_TOOL_ERROR)
                )
            elif turn.tool_call_count >= self._max_tool_calls:
                local_results.append(
                    AgentToolResult(call.id, call.name, False, error=self.LIMIT_ERROR)
                )
            else:
                turn.tool_call_count += 1
                turn.tools_used.append(call.name)
                forwarded.append(call)

        turn.pending_calls = reply.tool_calls
        turn.local_results = tuple(local_results)
        if not forwarded:
            # Không có gì cần Spring Boot thực thi: trả lỗi cho model và cho nó trả lời tiếp.
            return await self._continue_with(turn, turn.local_results)

        turn.turn_id = str(uuid4())
        turn.expires_at = self._clock() + self._turn_ttl
        await self._turns.save(turn)
        return AgentStep(
            status=AgentStepStatus.TOOL_CALLS,
            conversation_id=turn.conversation_id,
            intent=AgentIntent.DATA,
            turn_id=turn.turn_id,
            tool_calls=tuple(forwarded),
        )

    async def _finish(self, turn: AgentTurn, text: str) -> AgentStep:
        # Không có kết quả dữ liệu hợp lệ nào thì không để model tự nêu số liệu: trả lời từ chối
        # chuẩn do Spring Boot cung cấp (đúng vai trò và ngôn ngữ của người hỏi).
        data_answer = turn.successful_results > 0
        answer = text if data_answer and text else turn.refusal_message
        facts = FinancialFacts(turn.facts)
        # Monetary values cannot be verified by matching a bag of numbers: zero may belong
        # to overdue debt, not total debt. Use Spring's field-bound statements whenever
        # an outstanding total is available, regardless of the model's wording.
        system_facts_answer = data_answer and facts.has_outstanding()
        if system_facts_answer:
            # Tiền lấy từ câu chuẩn của hệ thống; các ý khác (phòng, trạng thái...) giữ của model.
            answer = FinancialAnswerComposer(NumericEvidence(turn.evidence), facts).compose(text)
        unsupported = self._unsupported_numbers(turn, answer) if data_answer else []
        if data_answer and not system_facts_answer and facts.contradicts(answer):
            unsupported.append("khẳng định hết nợ không khớp dữ liệu")
        if unsupported:
            # Có kết quả công cụ chưa đủ: mọi con số và khẳng định tài chính phải có căn cứ.
            # Thay bằng câu số liệu chuẩn của hệ thống nếu có, nếu không thì câu hướng dẫn.
            logger.warning("Agent answer failed verification, replaced: %s", unsupported)
            answer = "\n".join(facts.texts()) or self.UNVERIFIED_ANSWER.get(
                turn.response_language, self.UNVERIFIED_ANSWER["vi"]
            )
        interaction_id = await self._interactions.save_interaction(
            turn.conversation_id,
            turn.user_id,
            turn.question,
            answer,
            (),
            False,
            metadata={
                "intent": AgentIntent.DATA.value,
                "data_answer": data_answer,
                "tools_used": list(dict.fromkeys(turn.tools_used)),
                "tool_authorities": {
                    tool.name: list(tool.authorities)
                    for tool in turn.tools
                    if tool.name in turn.tools_used
                },
                "figures_verified": not unsupported,
                "answer_source": "system_facts" if system_facts_answer else "model",
            },
        )
        return AgentStep(
            status=AgentStepStatus.ANSWERED,
            conversation_id=turn.conversation_id,
            intent=AgentIntent.DATA,
            answer=answer,
            interaction_id=interaction_id,
            data_answer=data_answer,
        )

    async def _classify(self, prompt: str) -> AgentIntent:
        try:
            return await self._llm.classify_intent(prompt)
        except ExternalServiceRateLimitError:
            raise
        except Exception as exc:  # noqa: BLE001 - phân loại lỗi thì quay về luồng nội quy cũ
            logger.warning("Intent classification failed, falling back to RAG: %s", exc)
            return AgentIntent.REGULATION

    async def _answer_with_rag(
        self, command: StartAgentCommand, conversation_id: str, intent: AgentIntent
    ) -> AgentStep:
        answer = await self._ask_question.execute(
            AskQuestionCommand(
                question=command.question,
                conversation_id=conversation_id if command.conversation_id else None,
                user_id=command.user_id,
                response_tone=command.response_tone,
                response_language=command.response_language,
                allow_out_of_scope=command.allow_out_of_scope,
                use_regulations=command.use_regulations,
            )
        )
        return AgentStep(
            status=AgentStepStatus.ANSWERED,
            conversation_id=answer.conversation_id,
            intent=intent,
            answer=answer.answer,
            interaction_id=answer.interaction_id,
            citations=answer.citations,
            grounded=answer.grounded,
            out_of_scope_answer=answer.out_of_scope_answer,
        )

    @staticmethod
    def _unsupported_numbers(turn: AgentTurn, answer: str) -> list[str]:
        evidence = NumericEvidence(turn.evidence)
        unsupported = evidence.unsupported(answer)
        if set(turn.tools_used) & {
            "tra_cuu_du_lieu",
            "tra_cuu_nhan_vien",
            "tra_cuu_tai_san",
            "thong_ke_co_so_vat_chat",
            "hoa_don_dien_nuoc_phong",
            "yeu_cau_bao_tri",
            "nhan_phong",
            "dot_dang_ky",
            "yeu_cau_chuyen_tra_phong",
            "tai_san_phong_toi",
            "quy_dinh_hien_hanh",
        }:
            unsupported.extend(evidence.unsupported_counts(answer))
        return unsupported

    def _limit_size(self, result: AgentToolResult) -> AgentToolResult:
        if not result.ok:
            return result
        size = len(json.dumps(result.data, ensure_ascii=False, default=str))
        if size <= self._result_max_chars:
            return result
        # Trim display lists only; totals, aggregate values and financial facts stay intact.
        data = deepcopy(result.data)
        if isinstance(data, dict):
            while len(json.dumps(data, ensure_ascii=False, default=str)) > self._result_max_chars:
                candidates = self._display_lists(data)
                if not candidates:
                    break
                parent, key = max(
                    candidates,
                    key=lambda pair: len(json.dumps(pair[0][pair[1]], default=str)),
                )
                rows = parent[key]
                removed = max(1, len(rows) // 2)
                del rows[-removed:]
                parent["rowsOmitted"] = parent.get("rowsOmitted", 0) + removed
                if key in {"items", "rows"} and "rowsListed" in parent:
                    parent["rowsListed"] = len(rows)
                data["truncated"] = True
            if len(json.dumps(data, ensure_ascii=False, default=str)) <= self._result_max_chars:
                return AgentToolResult(result.id, result.name, True, data=data)
        return AgentToolResult(result.id, result.name, False, error=self.OVERSIZED_RESULT_ERROR)

    @classmethod
    def _display_lists(cls, data: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
        candidates = []
        for key, value in data.items():
            if key == "facts":
                continue
            if isinstance(value, list) and value:
                candidates.append((data, key))
            elif isinstance(value, dict):
                candidates.extend(cls._display_lists(value))
        return candidates
