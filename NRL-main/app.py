from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import webbrowser
import threading
import json
import os
from pathlib import Path
from intelligent_tutor import IntelligentTutor

app = Flask(__name__, static_folder='NRL-main')
CORS(app)

# Progress file path
PROGRESS_FILE = Path('user_progress.json')

# Initialize intelligent tutor with trained agent
tutor = None

def initialize_tutor():
    """Initialize the intelligent tutor with trained agent."""
    global tutor
    try:
        tutor = IntelligentTutor("trained_agent.pkl")
        stats = tutor.get_agent_stats()
        print(f"\n🧠 Intelligent Tutor initialized:")
        print(f"   - States learned: {stats['states_learned']}")
        print(f"   - Training status: {'✓ Trained' if stats['is_trained'] else '✗ Not trained'}\n")
        return True
    except Exception as e:
        print(f"✗ Error initializing tutor: {e}")
        tutor = None
        return False

COURSES = {
    "Machine Learning": {
        "id": "ml",
        "description": "Foundations of ML: supervised, unsupervised, evaluation.",
        "prerequisites": [],
        "total_points": 300,
        "levels": [
            {"name": "Beginner", "id": "beginner"},
            {"name": "Intermediate", "id": "intermediate"},
            {"name": "Advanced", "id": "advanced"}
        ]
    },
    "Deep Learning": {
        "id": "dl",
        "description": "Neural networks, CNNs/RNNs, training dynamics.",
        "prerequisites": ["ml"],
        "total_points": 300,
        "levels": [
            {"name": "Beginner", "id": "beginner"},
            {"name": "Intermediate", "id": "intermediate"},
            {"name": "Advanced", "id": "advanced"}
        ]
    },
    "Reinforcement Learning": {
        "id": "rl",
        "description": "MDPs, policies, Q-learning, simulators.",
        "prerequisites": ["ml", "dl"],
        "total_points": 300,
        "levels": [
            {"name": "Beginner", "id": "beginner"},
            {"name": "Intermediate", "id": "intermediate"},
            {"name": "Advanced", "id": "advanced", "note": "Includes RL Logic Simulator"}
        ]
    },
    "Data Science Basics": {
        "id": "ds",
        "description": "Statistics, data cleaning, visualization.",
        "prerequisites": [],
        "total_points": 200,
        "levels": [
            {"name": "Beginner", "id": "beginner"},
            {"name": "Intermediate", "id": "intermediate"},
            {"name": "Advanced", "id": "advanced"}
        ]
    },
    "Python for AI": {
        "id": "py",
        "description": "Python essentials for ML/AI tasks.",
        "prerequisites": [],
        "total_points": 200,
        "levels": [
            {"name": "Beginner", "id": "beginner"},
            {"name": "Intermediate", "id": "intermediate"},
            {"name": "Advanced", "id": "advanced"}
        ]
    }
}

ASSESSMENTS = {
    ("ml", "beginner"): [
        {"q": "What does supervised learning use?", "opts": ["Labeled data", "Unlabeled data", "No data"], "a": 0},
        {"q": "Which metric for classification?", "opts": ["MSE", "Accuracy", "Silhouette"], "a": 1},
        {"q": "KNN is a(n)...", "opts": ["Parametric model", "Non-parametric algorithm", "Reinforcement method"], "a": 1},
        {"q": "Train/test split helps prevent...", "opts": ["Overfitting", "Underflow", "Gradient explosion"], "a": 0},
        {"q": "Scaling features is useful for...", "opts": ["Tree models", "Distance-based models", "Rule-based systems"], "a": 1}
    ],
    ("ml", "intermediate"): [
        {"q": "Regularization adds...", "opts": ["Noise", "Penalty on complexity", "More layers"], "a": 1},
        {"q": "ROC-AUC measures...", "opts": ["Regression fit", "Ranking quality", "Clustering variance"], "a": 1},
        {"q": "Cross-validation helps...", "opts": ["Tune hyperparameters", "Collect data", "Increase model size"], "a": 0},
        {"q": "Grid search is used for...", "opts": ["Feature scaling", "Hyperparameter tuning", "Data labeling"], "a": 1},
        {"q": "Feature importance identifies...", "opts": ["Model loss", "Influential features", "Batch size"], "a": 1}
    ],
    ("ml", "advanced"): [
        {"q": "Gradient boosting builds...", "opts": ["Independent trees", "Trees sequentially to fix errors", "Random features only"], "a": 1},
        {"q": "Stacking combines...", "opts": ["Multiple models", "Single feature", "One loss"], "a": 0},
        {"q": "SHAP values explain...", "opts": ["Optimization steps", "Predictions locally", "Network depth"], "a": 1},
        {"q": "Calibrated classifiers improve...", "opts": ["Recall", "Probability estimates", "Data volume"], "a": 1},
        {"q": "Bayesian optimization tunes...", "opts": ["Weights", "Hyperparameters", "Labels"], "a": 1}
    ],
    ("dl", "beginner"): [
        {"q": "Activation functions introduce...", "opts": ["Linearity", "Non-linearity", "Normalization"], "a": 1},
        {"q": "CNNs are best for...", "opts": ["Text", "Images", "Tabular"], "a": 1},
        {"q": "ReLU outputs...", "opts": ["Negative values", "Max(0,x)", "Sigmoid"], "a": 1},
        {"q": "Epoch means...", "opts": ["One batch", "Full pass over data", "Validation only"], "a": 1},
        {"q": "Loss commonly used in classification...", "opts": ["MSE", "Cross-entropy", "Huber"], "a": 1}
    ],
    ("dl", "intermediate"): [
        {"q": "Dropout combats...", "opts": ["Underfitting", "Overfitting", "Vanishing gradients"], "a": 1},
        {"q": "Learning rate schedules...", "opts": ["Change optimizer", "Adjust step size over time", "Freeze layers"], "a": 1},
        {"q": "RNNs capture...", "opts": ["Spatial features", "Temporal dependencies", "Color histograms"], "a": 1},
        {"q": "Data augmentation helps...", "opts": ["Increase model size", "Improve generalization", "Reduce epochs to zero"], "a": 1},
        {"q": "Early stopping monitors...", "opts": ["Train loss", "Validation metric", "Batch index"], "a": 1}
    ],
    ("dl", "advanced"): [
        {"q": "BatchNorm helps by...", "opts": ["Adding noise", "Stabilizing activations", "Removing layers"], "a": 1},
        {"q": "Residual connections allow...", "opts": ["Gradient skipping", "Identity mapping", "Batching"], "a": 1},
        {"q": "Attention focuses on...", "opts": ["Random tokens", "Relevant parts of input", "GPU cores"], "a": 1},
        {"q": "Weight decay is...", "opts": ["L1", "L2 regularization", "Batch size"], "a": 1},
        {"q": "Transfer learning uses...", "opts": ["Random init", "Pretrained features", "No weights"], "a": 1}
    ],
    ("rl", "beginner"): [
        {"q": "An MDP consists of...", "opts": ["States, Actions, Rewards, Transitions", "Only rewards", "Only actions"], "a": 0},
        {"q": "Policy maps...", "opts": ["Actions to rewards", "States to actions", "Episodes to values"], "a": 1},
        {"q": "Reward encourages...", "opts": ["Exploration", "Desired behavior", "Data cleaning"], "a": 1},
        {"q": "Episode ends when...", "opts": ["Fixed steps", "Terminal state", "Loss=0"], "a": 1},
        {"q": "Value function estimates...", "opts": ["Immediate reward", "Expected return", "Batch size"], "a": 1}
    ],
    ("rl", "intermediate"): [
        {"q": "Q-learning update uses...", "opts": ["Model transitions", "Temporal difference", "Only Monte Carlo"], "a": 1},
        {"q": "ε-greedy controls...", "opts": ["Learning rate", "Exploration vs exploitation", "Reward scale"], "a": 1},
        {"q": "Discount factor γ in [0,1] weights...", "opts": ["Immediate reward", "Future rewards", "States"], "a": 1},
        {"q": "TD target includes...", "opts": ["Next state value", "Only current reward", "Batch index"], "a": 0},
        {"q": "Replay buffer is typical in...", "opts": ["Tabular Q", "Deep RL", "Clustering"], "a": 1}
    ],
    ("rl", "advanced"): [
        {"q": "Policy is...", "opts": ["Mapping states to actions", "Reward scaling", "Exploration rate"], "a": 0},
        {"q": "Bellman optimality applies to...", "opts": ["Supervised", "Optimal value functions", "Unsupervised"], "a": 1},
        {"q": "SARSA is...", "opts": ["Off-policy", "On-policy", "Model-based"], "a": 1},
        {"q": "DQN uses...", "opts": ["Linear function", "Deep network approximator", "Manual table"], "a": 1},
        {"q": "Advantage function is...", "opts": ["A reward", "Value difference", "Batch index"], "a": 1}
    ],
    ("ds", "beginner"): [
        {"q": "Mean vs Median: median is...", "opts": ["Sensitive to outliers", "Robust to outliers", "Equal to mean"], "a": 1},
        {"q": "Standardization scales...", "opts": ["To [0,1]", "To mean 0, std 1", "To integers"], "a": 1},
        {"q": "Missing values can be handled by...", "opts": ["Dropping", "Imputation", "Both"], "a": 2},
        {"q": "Visualization library...", "opts": ["NumPy", "Matplotlib", "Pandas only"], "a": 1},
        {"q": "Correlation measures...", "opts": ["Causation", "Linear relation", "Variance"], "a": 1}
    ],
    ("ds", "intermediate"): [
        {"q": "PCA reduces...", "opts": ["Samples", "Dimensionality", "Labels"], "a": 1},
        {"q": "Train/test leakage causes...", "opts": ["Better generalization", "Overoptimistic metrics", "No change"], "a": 1},
        {"q": "Feature engineering aims to...", "opts": ["Increase size", "Improve signals", "Remove targets"], "a": 1},
        {"q": "Outlier detection example...", "opts": ["KNN", "Isolation Forest", "Linear Regression"], "a": 1},
        {"q": "Cross-tab is used for...", "opts": ["Numeric only", "Categorical relationships", "Gradient descent"], "a": 1}
    ],
    ("ds", "advanced"): [
        {"q": "Time series differ by...", "opts": ["IID assumption", "Order dependency", "No change"], "a": 1},
        {"q": "ARIMA models...", "opts": ["Images", "Text", "Time series"], "a": 2},
        {"q": "Feature selection can use...", "opts": ["Random pick", "Mutual information", "Batch size"], "a": 1},
        {"q": "Anomaly scoring often uses...", "opts": ["Probability", "Domains only", "Shuffling"], "a": 0},
        {"q": "Pipelines bundle...", "opts": ["Data & models", "Hyperparams", "Labels"], "a": 0}
    ],
    ("py", "beginner"): [
        {"q": "List comprehension syntax is...", "opts": ["{x for x}", "[x for x in xs]", "(x for x)"], "a": 1},
        {"q": "Dict literal is...", "opts": ["[]", "{}", "()"], "a": 1},
        {"q": "String f-strings use...", "opts": ["%", "format()", "f''"], "a": 2},
        {"q": "Tuple is...", "opts": ["Mutable", "Immutable sequence", "Only numeric"], "a": 1},
        {"q": "Import NumPy...", "opts": ["import numpy as np", "import np", "from numpy import *"], "a": 0}
    ],
    ("py", "intermediate"): [
        {"q": "List vs generator...", "opts": ["Same memory", "Generator is lazy", "List is lazy"], "a": 1},
        {"q": "Context managers use...", "opts": ["__call__", "with protocol", "decorators only"], "a": 1},
        {"q": "List sorting API...", "opts": ["list.sort", "sorted", "Both"], "a": 2},
        {"q": "Exceptions caught by...", "opts": ["try/except", "if", "for"], "a": 0},
        {"q": "Virtual environments isolate...", "opts": ["OS", "Python deps", "Browsers"], "a": 1}
    ],
    ("py", "advanced"): [
        {"q": "Decorators modify...", "opts": ["Variables", "Functions/classes", "Modules"], "a": 1},
        {"q": "Generators yield...", "opts": ["Return once", "Multiple values over time", "Strings only"], "a": 1},
        {"q": "Multiprocessing uses...", "opts": ["Threads", "Processes", "Coroutines"], "a": 1},
        {"q": "Asyncio handles...", "opts": ["CPU-bound", "I/O-bound concurrency", "Only files"], "a": 1},
        {"q": "Typing improves...", "opts": ["Runtime", "Static clarity", "GPU"], "a": 1}
    ]
}
USER_PROGRESS = {}

def load_progress():
    """Load user progress from JSON file"""
    global USER_PROGRESS
    if PROGRESS_FILE.exists():
        try:
            with open(PROGRESS_FILE, 'r') as f:
                USER_PROGRESS = json.load(f)
            print(f"Loaded progress for {len(USER_PROGRESS)} users")
        except Exception as e:
            print(f"Error loading progress: {e}")
            USER_PROGRESS = {}
    else:
        USER_PROGRESS = {}

def save_progress():
    """Save user progress to JSON file"""
    try:
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(USER_PROGRESS, f, indent=2)
    except Exception as e:
        print(f"Error saving progress: {e}")

def get_user():
    return request.headers.get('X-User', 'guest')

@app.route('/api/courses')
def api_courses():
    return jsonify({"courses": COURSES})

@app.route('/api/assessments/<course_id>/<level_id>')
def api_assessments(course_id, level_id):
    qs = ASSESSMENTS.get((course_id, level_id), [])
    return jsonify({"questions": qs})

@app.route('/api/progress', methods=['GET'])
def api_progress_get():
    user = get_user()
    return jsonify(USER_PROGRESS.get(user, {"total_points": 0, "courses": {}}))

@app.route('/api/progress', methods=['POST'])
def api_progress_post():
    user = get_user()
    payload = request.json or {}
    course_id = payload.get('course_id')
    level_id = payload.get('level_id')
    points = int(payload.get('points', 0))
    completed = bool(payload.get('completed', False))

    up = USER_PROGRESS.setdefault(user, {"total_points": 0, "courses": {}})
    course = up["courses"].setdefault(course_id, {})
    level_progress = course.setdefault(level_id, {"completed": False, "points": 0})
    level_progress["completed"] = level_progress["completed"] or completed
    level_progress["points"] += points
    up["total_points"] += points
    
    # Save progress after each update
    save_progress()
    
    return jsonify({"ok": True, "progress": up})

@app.route('/api/agent/recommend', methods=['POST'])
def api_agent_recommend():
    """Get intelligent recommendation from trained RL agent."""
    if not tutor or not tutor.get_agent_stats()['is_trained']:
        return jsonify({
            "error": "Agent not available",
            "available": False
        }), 503
    
    user = get_user()
    user_data = USER_PROGRESS.get(user, {"total_points": 0, "courses": {}})
    
    # Extract student performance data
    courses_completed = [cid for cid, data in user_data.get('courses', {}).items() 
                        if any(lvl.get('completed') for lvl in data.values() if isinstance(lvl, dict))]
    
    # Calculate statistics
    total_correct = sum(lvl.get('points', 0) // 10 for course in user_data.get('courses', {}).values() 
                       for lvl in course.values() if isinstance(lvl, dict))
    total_questions = max(total_correct, 1)  # Avoid division by zero
    
    student_data = {
        'courses_completed': courses_completed,
        'current_course': request.json.get('current_course', 'ml') if request.json else 'ml',
        'correct_streak': request.json.get('correct_streak', 0) if request.json else 0,
        'wrong_streak': request.json.get('wrong_streak', 0) if request.json else 0,
        'total_questions': total_questions,
        'correct_answers': total_correct
    }
    
    try:
        recommendation = tutor.get_recommendation(student_data)
        return jsonify({
            "available": True,
            "recommendation": recommendation
        })
    except Exception as e:
        return jsonify({
            "error": str(e),
            "available": False
        }), 500

@app.route('/api/agent/top-recommendations', methods=['POST'])
def api_agent_top_recommendations():
    """Get top N recommendations from trained RL agent."""
    if not tutor or not tutor.get_agent_stats()['is_trained']:
        return jsonify({"error": "Agent not available"}), 503
    
    user = get_user()
    user_data = USER_PROGRESS.get(user, {"total_points": 0, "courses": {}})
    
    # Extract student performance data (same as above)
    courses_completed = [cid for cid, data in user_data.get('courses', {}).items() 
                        if any(lvl.get('completed') for lvl in data.values() if isinstance(lvl, dict))]
    
    total_correct = sum(lvl.get('points', 0) // 10 for course in user_data.get('courses', {}).values() 
                       for lvl in course.values() if isinstance(lvl, dict))
    total_questions = max(total_correct, 1)
    
    student_data = {
        'courses_completed': courses_completed,
        'current_course': request.json.get('current_course', 'ml') if request.json else 'ml',
        'correct_streak': request.json.get('correct_streak', 0) if request.json else 0,
        'wrong_streak': request.json.get('wrong_streak', 0) if request.json else 0,
        'total_questions': total_questions,
        'correct_answers': total_correct
    }
    
    n = request.json.get('n', 3) if request.json else 3
    
    try:
        recommendations = tutor.get_top_n_recommendations(student_data, n)
        return jsonify({"recommendations": recommendations})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/agent/stats')
def api_agent_stats():
    """Get statistics about the loaded RL agent."""
    if not tutor:
        return jsonify({"available": False, "error": "Agent not initialized"})
    
    stats = tutor.get_agent_stats()
    return jsonify({"available": True, "stats": stats})

@app.route('/')
def root():
    return app.send_static_file('dashboard.html')

@app.route('/system_overview')
def system_overview():
    return app.send_static_file('system_overview.html')

@app.route('/documentation')
def documentation():
    return app.send_static_file('project_documentation.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(app.static_folder, path)

if __name__ == '__main__':
    # Load existing progress on startup
    load_progress()
    
    # Open browser after a short delay
    threading.Timer(0.8, lambda: webbrowser.open('http://127.0.0.1:5000/')).start()
    
    # Run the Flask app
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
