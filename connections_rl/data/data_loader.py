"""
Data loading utilities for NYT Connections puzzles.

Handles loading, validation, and creation of puzzle data.
"""

import json
from pathlib import Path
from typing import Optional

from connections_rl.config import (
    PUZZLES_RAW_PATH,
    WORDS_PER_PUZZLE,
    CATEGORIES_PER_PUZZLE,
    WORDS_PER_CATEGORY,
)


def validate_puzzle(puzzle: dict) -> tuple[bool, str]:
    """
    Validate that a puzzle has the correct structure.
    
    Args:
        puzzle: Puzzle dictionary to validate
        
    Returns:
        (is_valid, error_message) tuple
    """
    # Check required keys
    if "words" not in puzzle:
        return False, "Missing 'words' key"
    if "categories" not in puzzle:
        return False, "Missing 'categories' key"
    
    words = puzzle["words"]
    categories = puzzle["categories"]
    
    # Check word count
    if len(words) != WORDS_PER_PUZZLE:
        return False, f"Expected {WORDS_PER_PUZZLE} words, got {len(words)}"
    
    # Check category count
    if len(categories) != CATEGORIES_PER_PUZZLE:
        return False, f"Expected {CATEGORIES_PER_PUZZLE} categories, got {len(categories)}"
    
    # Check each category
    all_category_words = set()
    for i, cat in enumerate(categories):
        if "label" not in cat:
            return False, f"Category {i} missing 'label'"
        if "words" not in cat:
            return False, f"Category {i} missing 'words'"
        
        cat_words = cat["words"]
        if len(cat_words) != WORDS_PER_CATEGORY:
            return False, f"Category '{cat['label']}' has {len(cat_words)} words, expected {WORDS_PER_CATEGORY}"
        
        # Check all category words exist in puzzle words
        for word in cat_words:
            if word not in words:
                return False, f"Category word '{word}' not found in puzzle words"
            if word in all_category_words:
                return False, f"Word '{word}' appears in multiple categories"
            all_category_words.add(word)
    
    # Check all words are accounted for
    if len(all_category_words) != WORDS_PER_PUZZLE:
        return False, f"Categories cover {len(all_category_words)} words, expected {WORDS_PER_PUZZLE}"
    
    return True, ""


def load_puzzles(path: Optional[Path] = None) -> list[dict]:
    """
    Load puzzles from a JSON file.
    
    Args:
        path: Path to puzzle JSON file. Defaults to PUZZLES_RAW_PATH.
        
    Returns:
        List of puzzle dictionaries
    """
    if path is None:
        path = PUZZLES_RAW_PATH
    
    if not path.exists():
        print(f"Puzzle file not found at {path}. Creating sample puzzles...")
        puzzles = create_sample_puzzles()
        save_puzzles(puzzles, path)
        return puzzles
    
    with open(path, "r") as f:
        data = json.load(f)
    
    # Handle both list format and dict with "puzzles" key
    if isinstance(data, list):
        puzzles = data
    elif isinstance(data, dict) and "puzzles" in data:
        puzzles = data["puzzles"]
    else:
        raise ValueError(f"Unexpected puzzle file format in {path}")
    
    # Validate all puzzles
    valid_puzzles = []
    for i, puzzle in enumerate(puzzles):
        is_valid, error = validate_puzzle(puzzle)
        if is_valid:
            valid_puzzles.append(puzzle)
        else:
            print(f"Warning: Puzzle {i} invalid: {error}")
    
    return valid_puzzles


def save_puzzles(puzzles: list[dict], path: Path) -> None:
    """Save puzzles to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"puzzles": puzzles}, f, indent=2)


def create_sample_puzzles() -> list[dict]:
    """
    Create sample puzzles for testing and development.
    
    These are synthetic puzzles designed to be solvable with
    semantic similarity approaches.
    """
    puzzles = [
        {
            "id": "sample_001",
            "words": [
                "SALMON", "TROUT", "BASS", "PERCH",  # Fish
                "RED", "BLUE", "GREEN", "YELLOW",     # Colors
                "APPLE", "BANANA", "ORANGE", "GRAPE", # Fruits
                "PIANO", "GUITAR", "DRUMS", "VIOLIN"  # Instruments
            ],
            "categories": [
                {"label": "FRESHWATER FISH", "words": ["SALMON", "TROUT", "BASS", "PERCH"], "difficulty": 1},
                {"label": "PRIMARY/BASIC COLORS", "words": ["RED", "BLUE", "GREEN", "YELLOW"], "difficulty": 1},
                {"label": "FRUITS", "words": ["APPLE", "BANANA", "ORANGE", "GRAPE"], "difficulty": 2},
                {"label": "MUSICAL INSTRUMENTS", "words": ["PIANO", "GUITAR", "DRUMS", "VIOLIN"], "difficulty": 2},
            ]
        },
        {
            "id": "sample_002",
            "words": [
                "PYTHON", "JAVA", "RUST", "GOLANG",    # Programming languages
                "MARS", "VENUS", "SATURN", "JUPITER",  # Planets
                "FORD", "TOYOTA", "HONDA", "BMW",      # Car brands
                "NIKE", "ADIDAS", "PUMA", "REEBOK"     # Shoe brands
            ],
            "categories": [
                {"label": "PROGRAMMING LANGUAGES", "words": ["PYTHON", "JAVA", "RUST", "GOLANG"], "difficulty": 2},
                {"label": "PLANETS", "words": ["MARS", "VENUS", "SATURN", "JUPITER"], "difficulty": 1},
                {"label": "CAR MANUFACTURERS", "words": ["FORD", "TOYOTA", "HONDA", "BMW"], "difficulty": 2},
                {"label": "ATHLETIC SHOE BRANDS", "words": ["NIKE", "ADIDAS", "PUMA", "REEBOK"], "difficulty": 2},
            ]
        },
        {
            "id": "sample_003",
            "words": [
                "COFFEE", "TEA", "ESPRESSO", "LATTE",     # Hot drinks (tricky: LATTE is coffee-based)
                "HAMMER", "SCREWDRIVER", "WRENCH", "SAW", # Tools
                "EAGLE", "HAWK", "FALCON", "OWL",         # Birds of prey
                "MONDAY", "FRIDAY", "SUNDAY", "WEDNESDAY" # Days
            ],
            "categories": [
                {"label": "CAFFEINATED BEVERAGES", "words": ["COFFEE", "TEA", "ESPRESSO", "LATTE"], "difficulty": 3},
                {"label": "HAND TOOLS", "words": ["HAMMER", "SCREWDRIVER", "WRENCH", "SAW"], "difficulty": 1},
                {"label": "BIRDS OF PREY", "words": ["EAGLE", "HAWK", "FALCON", "OWL"], "difficulty": 2},
                {"label": "DAYS OF THE WEEK", "words": ["MONDAY", "FRIDAY", "SUNDAY", "WEDNESDAY"], "difficulty": 1},
            ]
        },
        {
            "id": "sample_004",
            "words": [
                "KING", "QUEEN", "ROOK", "KNIGHT",        # Chess pieces
                "SPADE", "HEART", "DIAMOND", "CLUB",      # Card suits
                "SPRING", "SUMMER", "FALL", "WINTER",     # Seasons
                "NORTH", "SOUTH", "EAST", "WEST"          # Directions
            ],
            "categories": [
                {"label": "CHESS PIECES", "words": ["KING", "QUEEN", "ROOK", "KNIGHT"], "difficulty": 2},
                {"label": "CARD SUITS", "words": ["SPADE", "HEART", "DIAMOND", "CLUB"], "difficulty": 2},
                {"label": "SEASONS", "words": ["SPRING", "SUMMER", "FALL", "WINTER"], "difficulty": 1},
                {"label": "CARDINAL DIRECTIONS", "words": ["NORTH", "SOUTH", "EAST", "WEST"], "difficulty": 1},
            ]
        },
        {
            "id": "sample_005",
            "words": [
                # This puzzle has more subtle connections (harder)
                "ROCK", "PAPER", "SCISSORS", "LIZARD",     # Rock-paper-scissors-lizard
                "MERCURY", "SILVER", "GOLD", "PLATINUM",   # Precious metals / elements
                "SWIFT", "SPARROW", "ROBIN", "FINCH",      # Small birds (SWIFT is also Taylor Swift)
                "BREAK", "FIX", "MAKE", "TAKE"             # ___FAST words
            ],
            "categories": [
                {"label": "ROCK PAPER SCISSORS LIZARD SPOCK", "words": ["ROCK", "PAPER", "SCISSORS", "LIZARD"], "difficulty": 3},
                {"label": "PRECIOUS METALS", "words": ["MERCURY", "SILVER", "GOLD", "PLATINUM"], "difficulty": 2},
                {"label": "SMALL SONGBIRDS", "words": ["SWIFT", "SPARROW", "ROBIN", "FINCH"], "difficulty": 2},
                {"label": "___FAST", "words": ["BREAK", "FIX", "MAKE", "TAKE"], "difficulty": 4},
            ]
        },
    ]
    
    return puzzles


def get_puzzle_by_id(puzzle_id: str, puzzles: Optional[list[dict]] = None) -> Optional[dict]:
    """Get a specific puzzle by its ID."""
    if puzzles is None:
        puzzles = load_puzzles()
    
    for puzzle in puzzles:
        if puzzle.get("id") == puzzle_id:
            return puzzle
    return None


if __name__ == "__main__":
    # Create sample puzzles if run directly
    puzzles = create_sample_puzzles()
    save_puzzles(puzzles, PUZZLES_RAW_PATH)
    print(f"Created {len(puzzles)} sample puzzles at {PUZZLES_RAW_PATH}")

