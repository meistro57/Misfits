"""
AI Personality Engine - Core system for driving character behavior.

This module contains the central AI personality system that generates
dynamic character behavior, dialogue, and decision-making.
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# Issue #7: the action vocabulary the decision prompt may ask for and the
# dispatcher may act on. Kept as plain strings (not the ActionType enum) because
# ActionType lives in world_tick.py and importing it here would be circular;
# tests/test_action_contract.py asserts the two lists stay identical.
ACTION_VOCABULARY: List[str] = [
    "idle", "move", "talk", "interact", "work", "eat", "sleep",
    "socialize", "prank", "argue", "flirt", "hide", "explore",
]

# Words a model actually emits, mapped onto the closed vocabulary.
# Deliberately explicit and finite: a synonym table that grows by guesswork is
# how "nearest valid action" becomes "arbitrary valid action".
ACTION_SYNONYMS: Dict[str, str] = {
    "go": "move", "walk": "move", "run": "move", "wander": "move",
    "approach": "move", "head": "move", "travel": "move", "enter": "move",
    "chat": "talk", "speak": "talk", "say": "talk", "tell": "talk",
    "converse": "talk", "ask": "talk", "greet": "talk",
    "rest": "sleep", "nap": "sleep", "doze": "sleep", "relax": "sleep",
    "consume": "eat", "drink": "eat", "snack": "eat", "cook": "eat",
    "tease": "prank", "trick": "prank", "joke": "prank",
    "touch": "interact", "use": "interact", "pick_up": "interact",
    "examine": "interact", "inspect": "interact", "open": "interact",
    "hang_out": "socialize", "mingle": "socialize", "join": "socialize",
    "hang out": "socialize", "pick_up": "interact",
    "fight": "argue", "confront": "argue", "insult": "argue", "quarrel": "argue",
    "romance": "flirt", "compliment": "flirt",
    "avoid": "hide", "retreat": "hide",
    "investigate": "explore", "search": "explore", "look": "explore",
    "wait": "idle", "think": "idle", "nothing": "idle", "observe": "idle",
}


def normalize_action(raw: Optional[str]) -> str:
    """Map free-text model output onto the closed ACTION_VOCABULARY.

    Returns a member of ACTION_VOCABULARY or the sentinel "unknown". Never
    raises, never returns the raw sentence: the whole point of #7 is that an
    unexecutable intention must not become a world event or a stored memory.

    Matching order: exact word after case/whitespace/punctuation normalisation;
    then the first synonym keyword appearing in the phrase; then "unknown".
    "unknown" is NOT silently converted to "idle" here - the caller decides and
    records it, so a rising unknown rate stays visible.
    """
    if not raw or not isinstance(raw, str):
        return "unknown"

    # lower, strip markdown/quotes/bullets/punctuation, collapse whitespace
    text = raw.strip().lower()
    text = text.strip(" \t\n\r*`\"'.!?:;,[](){}")
    text = " ".join(text.split())
    if not text:
        return "unknown"

    if text in ACTION_VOCABULARY:
        return text

    # whole-phrase synonyms (checked before word scanning so "hang out" wins)
    phrase = text.replace("-", "_").replace(" ", "_")
    if phrase in ACTION_SYNONYMS:
        return ACTION_SYNONYMS[phrase]

    # Contiguous multi-word keys ("hang out", "pick up") must beat the single
    # words they contain; otherwise "hang out with Alice" resolves to "hang".
    multiword = sorted(
        (k for k in ACTION_SYNONYMS if "_" in k), key=len, reverse=True
    )
    for key in multiword:
        if key.replace("_", " ") in text:
            return ACTION_SYNONYMS[key]

    # then the first vocabulary word or synonym keyword, left to right
    words = text.replace("_", " ").replace("-", " ").split()
    for word in words:
        if word in ACTION_VOCABULARY:
            return word
        if word in ACTION_SYNONYMS:
            return ACTION_SYNONYMS[word]

    return "unknown"


@dataclass
class PersonalityTraits:
    """Character personality traits and behavioral weights."""
    base_traits: List[str]
    hidden_desires: List[str]
    behavioral_weights: Dict[str, float]
    dialogue_style: str


@dataclass
class WorldContext:
    """Current world state and context for AI decision making."""
    current_location: str
    nearby_characters: List[str]
    recent_events: List[Dict[str, Any]]
    time_of_day: str
    environment_state: Dict[str, Any]


@dataclass
class ActionDecision:
    """AI-generated action decision for a character."""
    action_type: str
    target: Optional[str]
    dialogue: Optional[str]
    internal_monologue: str
    emotional_state: str
    confidence: float


class LLMInterface(ABC):
    """Abstract interface for LLM communication."""

    @abstractmethod
    async def generate_response(self, prompt: str, context: Dict[str, Any]) -> str:
        """Generate AI response based on prompt and context."""
        pass


def _llm_text(response: Any) -> str:
    """Coerce whatever a provider returned into the str this engine parses.

    Issue #6: providers return an LLMResponse object carrying `.text`, while
    PersonalityCore parsed the value as if it were a string. Rather than assume
    one shape, accept the shapes that exist: LLMResponse.text, a .content attr,
    or a plain str. Anything else is a contract violation and is reported as
    such - silence here is what turned one bad attribute into a whole cast of
    'confused' characters.
    """
    if isinstance(response, str):
        return response
    for attr in ("text", "content"):
        value = getattr(response, attr, None)
        if isinstance(value, str):
            return value
    raise TypeError(
        "LLM provider returned %r; expected str or an object with .text/.content"
        % type(response).__name__
    )


class PersonalityCore:
    """Core personality system for individual characters."""

    def __init__(self, character_id: str, traits: PersonalityTraits,
                 llm_interface: LLMInterface):
        self.character_id = character_id
        self.traits = traits
        self.llm_interface = llm_interface
        self.memory_system = None  # Will be injected
        self.current_emotional_state = "neutral"
        self.recent_interactions = []

    def set_memory_system(self, memory_system):
        """Inject memory system dependency."""
        self.memory_system = memory_system

    async def process_world_tick(self, context: WorldContext) -> ActionDecision:
        """Process world state and generate character action."""

        # Gather relevant memories
        relevant_memories = []
        if self.memory_system:
            relevant_memories = self.memory_system.query_memories(
                self.character_id, str(context)
            )

        # Build AI prompt
        prompt = self._build_decision_prompt(context, relevant_memories)

        # Generate AI response
        response = await self.llm_interface.generate_response(prompt, {
            'character_id': self.character_id,
            'traits': self.traits,
            'context': context
        })

        # Parse response into ActionDecision (#6: providers return LLMResponse,
        # not str - coerce through one place instead of assuming a string).
        return self._parse_ai_response(_llm_text(response))

    async def respond_to_dialogue(self, speaker: str, message: str) -> str:
        """Generate character response to dialogue."""

        # Gather memories about the speaker
        speaker_memories = []
        if self.memory_system:
            speaker_memories = self.memory_system.query_memories(
                self.character_id, f"interactions with {speaker}"
            )

        # Build dialogue prompt
        prompt = self._build_dialogue_prompt(speaker, message, speaker_memories)

        # Generate response
        response = await self.llm_interface.generate_response(prompt, {
            'character_id': self.character_id,
            'traits': self.traits,
            'speaker': speaker,
            'message': message
        })

        return _llm_text(response)

    def _build_decision_prompt(self, context: WorldContext,
                              memories: List[Dict]) -> str:
        """Build AI prompt for decision making."""

        action_vocabulary = ", ".join(ACTION_VOCABULARY)
        prompt = f"""
You are {self.character_id}, a character with the following personality:
- Base traits: {', '.join(self.traits.base_traits)}
- Hidden desires: {', '.join(self.traits.hidden_desires)}
- Dialogue style: {self.traits.dialogue_style}
- Current emotional state: {self.current_emotional_state}

Current situation:
- Location: {context.current_location}
- Nearby characters: {', '.join(context.nearby_characters)}
- Time: {context.time_of_day}
- Recent events: {context.recent_events}

Relevant memories:
{self._format_memories(memories)}

What do you want to do next? Consider your personality traits, hidden desires,
and the current situation. Respond with your decision, including any dialogue
you want to say and your internal thoughts.

Format your response as:
ACTION: [exactly one of these words: {action_vocabulary}]
TARGET: [who or what you're targeting, if applicable]
DIALOGUE: [what you say out loud, if anything]
THOUGHTS: [your internal monologue]
EMOTION: [your current emotional state]
"""

        return prompt

    def _build_dialogue_prompt(self, speaker: str, message: str,
                              memories: List[Dict]) -> str:
        """Build AI prompt for dialogue response."""

        action_vocabulary = ", ".join(ACTION_VOCABULARY)
        prompt = f"""
You are {self.character_id}, a character with the following personality:
- Base traits: {', '.join(self.traits.base_traits)}
- Hidden desires: {', '.join(self.traits.hidden_desires)}
- Dialogue style: {self.traits.dialogue_style}
- Current emotional state: {self.current_emotional_state}

{speaker} just said to you: "{message}"

Your memories of {speaker}:
{self._format_memories(memories)}

How do you respond? Stay true to your personality and relationship with {speaker}.
Only provide your spoken response, nothing else.
"""

        return prompt

    def _format_memories(self, memories: List[Dict]) -> str:
        """Format memories for inclusion in prompts."""
        if not memories:
            return "No significant memories."

        formatted = []
        for memory in memories[:5]:  # Limit to top 5 memories
            formatted.append(f"- {memory.get('event', 'Unknown event')}")

        return '\n'.join(formatted)

    def _parse_ai_response(self, response: str) -> ActionDecision:
        """Parse AI response into structured ActionDecision."""

        # Simple parsing - in production this would be more robust
        lines = response.strip().split('\n')

        action_type = "idle"
        target = None
        dialogue = None
        thoughts = "I'm thinking..."
        emotion = "neutral"

        for line in lines:
            line = line.strip()
            # Models routinely wrap the label in markdown (**ACTION:**, - ACTION:)
            line = line.lstrip("-*> ").replace("**", "").strip()
            if line.startswith("ACTION:"):
                action_type = line[7:].strip()
            elif line.startswith("TARGET:"):
                target = line[7:].strip()
            elif line.startswith("DIALOGUE:"):
                dialogue = line[9:].strip()
            elif line.startswith("THOUGHTS:"):
                thoughts = line[9:].strip()
            elif line.startswith("EMOTION:"):
                emotion = line[8:].strip()

        # Issue #7: the model speaks free text; the dispatcher speaks a closed
        # vocabulary. Clamp here, at the boundary, and keep the original token so
        # a rising unknown rate can be seen rather than guessed at.
        raw_action = action_type
        action_type = normalize_action(raw_action)
        if action_type == "unknown":
            logger.warning(
                "Character %s emitted unrecognised ACTION %r; clamped to 'idle'. "
                "It will not be executed and will not become a world event.",
                self.character_id, raw_action,
            )

        return ActionDecision(
            action_type=action_type,
            target=target,
            dialogue=dialogue,
            internal_monologue=thoughts,
            emotional_state=emotion,
            confidence=0.8  # Default confidence
        )


class AIPersonalityEngine:
    """Main engine managing all character personalities."""

    def __init__(self, llm_interface: LLMInterface):
        self.llm_interface = llm_interface
        self.characters: Dict[str, PersonalityCore] = {}
        self.memory_system = None

    def set_memory_system(self, memory_system):
        """Set memory system for all characters."""
        self.memory_system = memory_system
        for character in self.characters.values():
            character.set_memory_system(memory_system)

    def create_character(self, character_id: str, traits: PersonalityTraits) -> PersonalityCore:
        """Create a new character with given personality traits."""

        character = PersonalityCore(character_id, traits, self.llm_interface)
        if self.memory_system:
            character.set_memory_system(self.memory_system)

        self.characters[character_id] = character
        return character

    def get_character(self, character_id: str) -> Optional[PersonalityCore]:
        """Get character by ID."""
        return self.characters.get(character_id)

    async def process_all_characters(self, context: WorldContext) -> Dict[str, ActionDecision]:
        """Process world tick for all characters."""

        decisions = {}
        for char_id, character in self.characters.items():
            try:
                decision = await character.process_world_tick(context)
                decisions[char_id] = decision
            except Exception as e:
                print(f"Error processing character {char_id}: {e}")
                # Fallback behavior
                decisions[char_id] = ActionDecision(
                    action_type="idle",
                    target=None,
                    dialogue=None,
                    internal_monologue="I'm confused...",
                    emotional_state="confused",
                    confidence=0.1
                )

        return decisions