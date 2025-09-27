"""
LLM Interface - Provides structured communication with Large Language Models
Addresses hallucination, feedback loops, and diversity maintenance
"""

import json
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import random


@dataclass
class ArchitectureMutation:
    """Represents a mutation to apply to an architecture"""
    mutation_type: str  # 'add_layer', 'remove_layer', 'modify_layer', 'change_connection'
    target_layer: Optional[int] = None
    parameters: Dict[str, Any] = None
    confidence: float = 0.0
    reasoning: str = ""


@dataclass
class EvolutionPrompt:
    """Structured prompt for LLM evolution guidance"""
    context: str
    current_architecture: Dict
    performance_metrics: Dict[str, float]
    concept_guidance: Dict[str, Any]
    diversity_requirements: Dict[str, Any]
    constraints: Dict[str, Any]


class LLMInterface(ABC):
    """Abstract interface for LLM communication"""
    
    @abstractmethod
    def generate_architecture_mutations(self, prompt: EvolutionPrompt) -> List[ArchitectureMutation]:
        """Generate architecture mutations based on evolution prompt"""
        pass
    
    @abstractmethod
    def validate_mutation(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate if mutation is feasible and safe"""
        pass
    
    @abstractmethod
    def explain_evolution_decision(self, mutation: ArchitectureMutation) -> str:
        """Generate explanation for evolution decision"""
        pass


class MockLLMInterface(LLMInterface):
    """
    Mock LLM interface for testing and demonstration
    Simulates LLM behavior without actual API calls
    """
    
    def __init__(self, 
                 creativity_level: float = 0.7,
                 safety_threshold: float = 0.8,
                 diversity_bonus: float = 0.2):
        self.creativity_level = creativity_level
        self.safety_threshold = safety_threshold
        self.diversity_bonus = diversity_bonus
        
        # Predefined mutation templates
        self.mutation_templates = {
            'add_layer': [
                {'class': 'ConvKXBNRELU', 'in': '{prev_out}', 'out': '{new_out}', 's': 1, 'k': 3},
                {'class': 'SuperResK1KXK1', 'in': '{prev_out}', 'out': '{new_out}', 's': 1, 'k': 3, 'L': 1, 'btn': '{btn_size}'},
                {'class': 'SuperResK1KXK1', 'in': '{prev_out}', 'out': '{new_out}', 's': 2, 'k': 3, 'L': 2, 'btn': '{btn_size}'}
            ],
            'modify_layer': [
                {'parameter': 'out', 'operation': 'increase', 'factor': 1.2},
                {'parameter': 'out', 'operation': 'decrease', 'factor': 0.8},
                {'parameter': 'k', 'operation': 'change', 'values': [3, 5, 7]},
                {'parameter': 'L', 'operation': 'increase', 'factor': 1.5},
                {'parameter': 'L', 'operation': 'decrease', 'factor': 0.7}
            ],
            'remove_layer': [
                {'condition': 'redundant', 'confidence': 0.6},
                {'condition': 'inefficient', 'confidence': 0.7}
            ]
        }
    
    def generate_architecture_mutations(self, prompt: EvolutionPrompt) -> List[ArchitectureMutation]:
        """Generate architecture mutations based on evolution prompt"""
        mutations = []
        
        # Analyze current performance and concept guidance
        performance = prompt.performance_metrics
        guidance = prompt.concept_guidance
        constraints = prompt.constraints
        
        # Determine mutation strategy based on guidance
        recommendation = guidance.get('recommendation', 'explore')
        focus_areas = guidance.get('focus_areas', [])
        adaptation_strength = guidance.get('adaptation_strength', 0.1)
        
        # Generate mutations based on strategy
        if recommendation == 'adapt_aggressively':
            mutations.extend(self._generate_aggressive_mutations(prompt, 3))
        elif recommendation == 'adapt_moderately':
            mutations.extend(self._generate_moderate_mutations(prompt, 2))
        else:  # explore
            mutations.extend(self._generate_exploratory_mutations(prompt, 2))
        
        # Add diversity mutations
        if guidance.get('concept_stability', 1.0) < 0.7:
            mutations.extend(self._generate_diversity_mutations(prompt, 1))
        
        # Filter and validate mutations
        valid_mutations = []
        for mutation in mutations:
            if self.validate_mutation(mutation, constraints):
                valid_mutations.append(mutation)
        
        return valid_mutations[:5]  # Limit to 5 mutations
    
    def _generate_aggressive_mutations(self, prompt: EvolutionPrompt, count: int) -> List[ArchitectureMutation]:
        """Generate aggressive mutations for high drift scenarios"""
        mutations = []
        current_arch = prompt.current_architecture
        
        for i in range(count):
            mutation_type = random.choice(['add_layer', 'modify_layer', 'remove_layer'])
            
            if mutation_type == 'add_layer':
                mutation = self._create_add_layer_mutation(current_arch, aggressive=True)
            elif mutation_type == 'modify_layer':
                mutation = self._create_modify_layer_mutation(current_arch, aggressive=True)
            else:  # remove_layer
                mutation = self._create_remove_layer_mutation(current_arch, aggressive=True)
            
            mutations.append(mutation)
        
        return mutations
    
    def _generate_moderate_mutations(self, prompt: EvolutionPrompt, count: int) -> List[ArchitectureMutation]:
        """Generate moderate mutations for medium drift scenarios"""
        mutations = []
        current_arch = prompt.current_architecture
        
        for i in range(count):
            mutation_type = random.choice(['modify_layer', 'add_layer'])
            
            if mutation_type == 'add_layer':
                mutation = self._create_add_layer_mutation(current_arch, aggressive=False)
            else:  # modify_layer
                mutation = self._create_modify_layer_mutation(current_arch, aggressive=False)
            
            mutations.append(mutation)
        
        return mutations
    
    def _generate_exploratory_mutations(self, prompt: EvolutionPrompt, count: int) -> List[ArchitectureMutation]:
        """Generate exploratory mutations for low drift scenarios"""
        mutations = []
        current_arch = prompt.current_architecture
        
        for i in range(count):
            mutation_type = random.choice(['modify_layer', 'add_layer'])
            
            if mutation_type == 'add_layer':
                mutation = self._create_add_layer_mutation(current_arch, exploratory=True)
            else:  # modify_layer
                mutation = self._create_modify_layer_mutation(current_arch, exploratory=True)
            
            mutations.append(mutation)
        
        return mutations
    
    def _generate_diversity_mutations(self, prompt: EvolutionPrompt, count: int) -> List[ArchitectureMutation]:
        """Generate mutations to increase population diversity"""
        mutations = []
        current_arch = prompt.current_architecture
        
        for i in range(count):
            # Create unusual but valid mutations
            mutation = ArchitectureMutation(
                mutation_type='modify_layer',
                target_layer=random.randint(0, len(current_arch.get('structure_info', [])) - 1),
                parameters={
                    'parameter': 'k',
                    'operation': 'change',
                    'values': [5, 7]  # Unusual kernel sizes
                },
                confidence=0.6,
                reasoning="Increase diversity with unusual kernel sizes"
            )
            mutations.append(mutation)
        
        return mutations
    
    def _create_add_layer_mutation(self, architecture: Dict, aggressive: bool = False, exploratory: bool = False) -> ArchitectureMutation:
        """Create a mutation to add a new layer"""
        structure_info = architecture.get('structure_info', [])
        
        if not structure_info:
            return None
        
        # Determine insertion point
        if aggressive:
            insertion_point = random.randint(0, len(structure_info))
        else:
            insertion_point = len(structure_info)  # Add at end
        
        # Get previous layer output
        if insertion_point > 0:
            prev_out = structure_info[insertion_point - 1].get('out', 64)
        else:
            prev_out = 3  # Input channels
        
        # Determine new layer parameters
        if aggressive:
            new_out = int(prev_out * random.uniform(1.5, 2.5))
            btn_size = int(new_out * random.uniform(0.3, 0.7))
        elif exploratory:
            new_out = int(prev_out * random.uniform(0.8, 1.2))
            btn_size = int(new_out * random.uniform(0.2, 0.4))
        else:
            new_out = int(prev_out * random.uniform(1.2, 1.8))
            btn_size = int(new_out * random.uniform(0.3, 0.5))
        
        # Choose layer template
        template = random.choice(self.mutation_templates['add_layer'])
        parameters = template.copy()
        
        # Fill in template parameters
        for key, value in parameters.items():
            if isinstance(value, str):
                if '{prev_out}' in value:
                    parameters[key] = prev_out
                elif '{new_out}' in value:
                    parameters[key] = new_out
                elif '{btn_size}' in value:
                    parameters[key] = btn_size
        
        return ArchitectureMutation(
            mutation_type='add_layer',
            target_layer=insertion_point,
            parameters=parameters,
            confidence=0.7 if aggressive else 0.8,
            reasoning=f"Add layer to {'aggressively' if aggressive else 'moderately'} improve architecture"
        )
    
    def _create_modify_layer_mutation(self, architecture: Dict, aggressive: bool = False, exploratory: bool = False) -> ArchitectureMutation:
        """Create a mutation to modify an existing layer"""
        structure_info = architecture.get('structure_info', [])
        
        if not structure_info:
            return None
        
        # Choose target layer
        target_layer = random.randint(0, len(structure_info) - 1)
        layer = structure_info[target_layer]
        
        # Choose modification
        modification = random.choice(self.mutation_templates['modify_layer'])
        parameter = modification['parameter']
        operation = modification['operation']
        
        # Apply modification
        if operation == 'increase':
            factor = modification['factor']
            if aggressive:
                factor *= 1.5
            new_value = int(layer.get(parameter, 64) * factor)
        elif operation == 'decrease':
            factor = modification['factor']
            if aggressive:
                factor *= 0.5
            new_value = int(layer.get(parameter, 64) * factor)
        elif operation == 'change':
            new_value = random.choice(modification['values'])
        else:
            new_value = layer.get(parameter, 64)
        
        return ArchitectureMutation(
            mutation_type='modify_layer',
            target_layer=target_layer,
            parameters={
                'parameter': parameter,
                'old_value': layer.get(parameter, 64),
                'new_value': new_value
            },
            confidence=0.8,
            reasoning=f"Modify {parameter} to {'aggressively' if aggressive else 'moderately'} optimize performance"
        )
    
    def _create_remove_layer_mutation(self, architecture: Dict, aggressive: bool = False) -> ArchitectureMutation:
        """Create a mutation to remove a layer"""
        structure_info = architecture.get('structure_info', [])
        
        if len(structure_info) <= 2:  # Don't remove if too few layers
            return None
        
        # Choose layer to remove (not first or last)
        removable_layers = list(range(1, len(structure_info) - 1))
        if not removable_layers:
            return None
        
        target_layer = random.choice(removable_layers)
        
        return ArchitectureMutation(
            mutation_type='remove_layer',
            target_layer=target_layer,
            parameters={
                'condition': 'redundant' if not aggressive else 'inefficient',
                'confidence': 0.6 if not aggressive else 0.7
            },
            confidence=0.6,
            reasoning="Remove redundant layer to improve efficiency"
        )
    
    def validate_mutation(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate if mutation is feasible and safe"""
        # Check basic constraints
        if mutation.confidence < self.safety_threshold:
            return False
        
        # Check mutation-specific constraints
        if mutation.mutation_type == 'add_layer':
            return self._validate_add_layer(mutation, constraints)
        elif mutation.mutation_type == 'modify_layer':
            return self._validate_modify_layer(mutation, constraints)
        elif mutation.mutation_type == 'remove_layer':
            return self._validate_remove_layer(mutation, constraints)
        
        return True
    
    def _validate_add_layer(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate add layer mutation"""
        max_layers = constraints.get('max_layers', 50)
        max_channels = constraints.get('max_channels', 2048)
        
        # Check layer count constraint
        current_layers = constraints.get('current_layers', 0)
        if current_layers >= max_layers:
            return False
        
        # Check channel constraint
        new_out = mutation.parameters.get('out', 0)
        if new_out > max_channels:
            return False
        
        return True
    
    def _validate_modify_layer(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate modify layer mutation"""
        max_channels = constraints.get('max_channels', 2048)
        min_channels = constraints.get('min_channels', 8)
        
        new_value = mutation.parameters.get('new_value', 0)
        if new_value > max_channels or new_value < min_channels:
            return False
        
        return True
    
    def _validate_remove_layer(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate remove layer mutation"""
        min_layers = constraints.get('min_layers', 3)
        current_layers = constraints.get('current_layers', 0)
        
        if current_layers <= min_layers:
            return False
        
        return True
    
    def explain_evolution_decision(self, mutation: ArchitectureMutation) -> str:
        """Generate explanation for evolution decision"""
        explanations = {
            'add_layer': f"Adding new layer to increase model capacity and improve feature extraction",
            'modify_layer': f"Modifying layer parameters to optimize performance and efficiency",
            'remove_layer': f"Removing redundant layer to reduce computational overhead"
        }
        
        base_explanation = explanations.get(mutation.mutation_type, "Applying architecture mutation")
        
        if mutation.reasoning:
            return f"{base_explanation}. {mutation.reasoning}"
        
        return base_explanation


class RealLLMInterface(LLMInterface):
    """
    Real LLM interface for production use
    Integrates with actual LLM APIs (OpenAI, Anthropic, etc.)
    """
    
    def __init__(self, 
                 api_key: str,
                 model_name: str = "gpt-4",
                 max_tokens: int = 1000,
                 temperature: float = 0.7):
        self.api_key = api_key
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # Initialize API client (placeholder)
        self.client = None  # Would initialize actual API client here
    
    def generate_architecture_mutations(self, prompt: EvolutionPrompt) -> List[ArchitectureMutation]:
        """Generate architecture mutations using real LLM"""
        # This would make actual API calls to LLM
        # For now, fall back to mock implementation
        mock_interface = MockLLMInterface()
        return mock_interface.generate_architecture_mutations(prompt)
    
    def validate_mutation(self, mutation: ArchitectureMutation, constraints: Dict) -> bool:
        """Validate mutation using LLM reasoning"""
        # This would use LLM to validate mutations
        # For now, use basic validation
        mock_interface = MockLLMInterface()
        return mock_interface.validate_mutation(mutation, constraints)
    
    def explain_evolution_decision(self, mutation: ArchitectureMutation) -> str:
        """Generate explanation using LLM"""
        # This would use LLM to generate explanations
        # For now, use mock implementation
        mock_interface = MockLLMInterface()
        return mock_interface.explain_evolution_decision(mutation)
