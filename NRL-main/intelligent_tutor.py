"""
Intelligent Tutoring Module - Uses trained Q-Learning agent for adaptive teaching.

This module integrates the trained Q-Learning agent to provide intelligent,
personalized recommendations based on student performance and state.
"""

import pickle
from typing import Dict, Tuple, Optional, List
from pathlib import Path
from q_agent import QLearningAgent
from config import ACTIONS, KNOWLEDGE_LEVELS, QUESTION_DIFFICULTIES, ENGAGEMENT_LEVELS


class IntelligentTutor:
    """
    Intelligent tutoring system that uses trained Q-Learning agent to make
    adaptive teaching decisions based on student state.
    """
    
    def __init__(self, agent_path: str = "trained_agent.pkl"):
        """
        Initialize the intelligent tutor with a trained agent.
        
        Args:
            agent_path: Path to the trained Q-learning agent file
        """
        self.agent = QLearningAgent()
        self.agent_path = Path(agent_path)
        
        # Load the trained agent
        if self.agent_path.exists():
            try:
                with open(self.agent_path, 'rb') as f:
                    self.agent.q_table = pickle.load(f)
                print(f"✓ Loaded trained agent with {len(self.agent.q_table)} states")
            except Exception as e:
                print(f"✗ Error loading agent: {e}")
                self.agent.q_table = {}
        else:
            print(f"✗ Agent file not found: {agent_path}")
            self.agent.q_table = {}
    
    def map_student_to_state(self, student_data: Dict) -> Tuple[int, int, int, int, int, int]:
        """
        Map student performance data to RL agent state representation.
        
        Args:
            student_data: Dictionary containing:
                - courses_completed: list of completed course IDs
                - current_course: current course ID
                - correct_streak: consecutive correct answers
                - wrong_streak: consecutive wrong answers
                - total_questions: total questions attempted
                - correct_answers: total correct answers
                
        Returns:
            State tuple: (knowledge, topic, difficulty, correct_streak, wrong_streak, engagement)
        """
        # Knowledge level based on performance
        if student_data.get('total_questions', 0) == 0:
            knowledge = 0  # Beginner
        else:
            accuracy = student_data.get('correct_answers', 0) / student_data.get('total_questions', 1)
            if accuracy >= 0.75:
                knowledge = 2  # Advanced
            elif accuracy >= 0.50:
                knowledge = 1  # Intermediate
            else:
                knowledge = 0  # Beginner
        
        # Topic based on courses completed
        courses_completed = len(student_data.get('courses_completed', []))
        topic = min(courses_completed, 2)  # 0, 1, or 2
        
        # Difficulty based on recent performance
        recent_correct = student_data.get('correct_streak', 0)
        if recent_correct >= 3:
            difficulty = 2  # Can handle hard
        elif recent_correct >= 1:
            difficulty = 1  # Medium level
        else:
            difficulty = 0  # Start easy
        
        # Streaks (capped according to environment constraints)
        correct_streak = min(student_data.get('correct_streak', 0), 5)
        wrong_streak = min(student_data.get('wrong_streak', 0), 3)
        
        # Engagement based on activity
        total_q = student_data.get('total_questions', 0)
        if total_q > 15:
            engagement = 2  # High engagement
        elif total_q > 5:
            engagement = 1  # Medium
        else:
            engagement = 1  # Start medium
        
        return (knowledge, topic, difficulty, correct_streak, wrong_streak, engagement)
    
    def get_recommendation(self, student_data: Dict) -> Dict:
        """
        Get intelligent recommendation based on student state.
        
        Args:
            student_data: Student performance data
            
        Returns:
            Dictionary with recommendation details
        """
        # Convert student data to RL state
        state = self.map_student_to_state(student_data)
        
        # Get best action from trained agent (greedy policy, no exploration)
        action = self.agent.get_policy(state)
        action_name = ACTIONS[action]
        
        # Get Q-values for all actions in this state
        q_values = self.agent.q_table.get(state, [0.0] * len(ACTIONS))
        
        # Interpret action and create recommendation
        recommendation = {
            "action": action_name,
            "action_id": action,
            "state": {
                "knowledge_level": KNOWLEDGE_LEVELS[state[0]],
                "topic": state[1],
                "difficulty": QUESTION_DIFFICULTIES[state[2]],
                "correct_streak": state[3],
                "wrong_streak": state[4],
                "engagement": ENGAGEMENT_LEVELS[state[5]]
            },
            "q_value": q_values[action],
            "confidence": self._calculate_confidence(q_values, action),
            "interpretation": self._interpret_action(action, state)
        }
        
        return recommendation
    
    def get_top_n_recommendations(self, student_data: Dict, n: int = 3) -> List[Dict]:
        """
        Get top N recommended actions for a student.
        
        Args:
            student_data: Student performance data
            n: Number of top recommendations to return
            
        Returns:
            List of recommendation dictionaries, sorted by Q-value
        """
        state = self.map_student_to_state(student_data)
        q_values = self.agent.q_table.get(state, [0.0] * len(ACTIONS))
        
        # Get indices sorted by Q-value (descending)
        sorted_actions = sorted(range(len(q_values)), key=lambda i: q_values[i], reverse=True)
        
        recommendations = []
        for action in sorted_actions[:n]:
            recommendations.append({
                "action": ACTIONS[action],
                "action_id": action,
                "q_value": q_values[action],
                "interpretation": self._interpret_action(action, state)
            })
        
        return recommendations
    
    def _calculate_confidence(self, q_values: List[float], action: int) -> str:
        """Calculate confidence level based on Q-value distribution."""
        if not q_values or len(q_values) == 0:
            return "Unknown"
        
        max_q = max(q_values)
        min_q = min(q_values)
        action_q = q_values[action]
        
        if max_q == min_q:
            return "Low"
        
        # Normalize confidence
        normalized = (action_q - min_q) / (max_q - min_q) if max_q != min_q else 0.5
        
        if normalized >= 0.8:
            return "Very High"
        elif normalized >= 0.6:
            return "High"
        elif normalized >= 0.4:
            return "Medium"
        else:
            return "Low"
    
    def _interpret_action(self, action: int, state: Tuple) -> str:
        """
        Provide human-readable interpretation of the action in context.
        
        Args:
            action: Action ID
            state: Current state tuple
            
        Returns:
            Interpretation string
        """
        action_name = ACTIONS[action]
        knowledge = KNOWLEDGE_LEVELS[state[0]]
        correct_streak = state[3]
        wrong_streak = state[4]
        
        interpretations = {
            0: f"Present an easy question to build confidence. Student is at {knowledge} level.",
            1: f"Present a medium difficulty question for appropriate challenge.",
            2: f"Challenge the student with a hard question. They're ready!",
            3: f"Provide a hint to help the student progress. Wrong streak: {wrong_streak}",
            4: f"Review previous material to strengthen fundamentals.",
            5: f"Move to next topic. Student shows mastery with {correct_streak} correct streak!",
            6: f"End the session. Good stopping point to maximize retention."
        }
        
        return interpretations.get(action, "Recommendation from trained agent.")
    
    def get_difficulty_recommendation(self, student_data: Dict) -> str:
        """
        Specifically recommend question difficulty level.
        
        Args:
            student_data: Student performance data
            
        Returns:
            "easy", "medium", or "hard"
        """
        state = self.map_student_to_state(student_data)
        action = self.agent.get_policy(state)
        
        # Map action to difficulty
        difficulty_map = {
            0: "easy",
            1: "medium",
            2: "hard"
        }
        
        # If action is question-related, return that difficulty
        if action in difficulty_map:
            return difficulty_map[action]
        
        # Otherwise, base on knowledge level
        knowledge_level = state[0]
        if knowledge_level == 2:
            return "hard"
        elif knowledge_level == 1:
            return "medium"
        else:
            return "easy"
    
    def should_give_hint(self, student_data: Dict) -> bool:
        """
        Determine if a hint should be given based on agent policy.
        
        Args:
            student_data: Student performance data
            
        Returns:
            True if hint is recommended
        """
        state = self.map_student_to_state(student_data)
        action = self.agent.get_policy(state)
        return action == 3  # Give_Hint action
    
    def should_end_session(self, student_data: Dict) -> bool:
        """
        Determine if session should end based on agent policy.
        
        Args:
            student_data: Student performance data
            
        Returns:
            True if session end is recommended
        """
        state = self.map_student_to_state(student_data)
        action = self.agent.get_policy(state)
        return action == 6  # End_Session action
    
    def get_agent_stats(self) -> Dict:
        """
        Get statistics about the loaded agent.
        
        Returns:
            Dictionary with agent statistics
        """
        return {
            "states_learned": len(self.agent.q_table),
            "total_state_action_pairs": len(self.agent.q_table) * len(ACTIONS) if self.agent.q_table else 0,
            "is_trained": len(self.agent.q_table) > 0,
            "agent_path": str(self.agent_path)
        }
