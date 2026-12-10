"""Gesture -> communicative intent -> spoken phrase.

The original VoxWear vocabulary (hello, water, pain, ...) came from a private FPV dataset
that is no longer available.  The rebuilt system is trained on the 34 HaGRIDv2 classes, so
each HaGRID hand shape is assigned a communication meaning that fits the VoxWear use cases
(healthcare, noisy industrial floors, accessibility).  The mapping is a configuration
choice, not something learned; it can be edited freely without retraining.
"""

GESTURE_INTENTS = {
    # gesture            (intent,                 default phrase spoken by VoxWear)
    "palm":             ("greeting",             "Hello!"),
    "like":             ("affirm",               "Yes."),
    "dislike":          ("deny",                 "No."),
    "ok":               ("acknowledge",          "Okay, that's fine."),
    "stop":             ("stop",                 "Please stop."),
    "stop_inverted":    ("wait",                 "Please wait a moment."),
    "call":             ("call_request",         "Please call someone for me."),
    "mute":             ("quiet_request",        "Could you please be quiet?"),
    "timeout":          ("break_request",        "I need a short break."),
    "xsign":            ("cancel",               "Cancel that, please."),
    "hand_heart":       ("gratitude",            "Thank you so much."),
    "hand_heart2":      ("gratitude",            "Thank you, I appreciate it."),
    "holy":             ("please",               "Please, I need your help."),
    "point":            ("attention",            "Look over there."),
    "grabbing":         ("give_request",         "Could you give me that?"),
    "grip":             ("drink_request",        "I would like some water."),
    "fist":             ("medical_alert",        "I am in pain."),
    "take_picture":     ("photo_request",        "Can you take a picture?"),
    "thumb_index":      ("small_amount",         "Just a little, please."),
    "thumb_index2":     ("money",                "How much does it cost?"),
    "little_finger":    ("toilet_request",       "I need to use the restroom."),
    "rock":             ("happy",                "I'm feeling great!"),
    "three_gun":        ("direction_request",    "Which way should I go?"),
    "middle_finger":    ("ignore",               ""),     # offensive gesture: never spoken
    "one":              ("number",               "One."),
    "two_up":           ("number",               "Two."),
    "two_up_inverted":  ("number",               "Two."),
    "peace":            ("number",               "Two."),
    "peace_inverted":   ("number",               "Two."),
    "three":            ("number",               "Three."),
    "three2":           ("number",               "Three."),
    "three3":           ("number",               "Three."),
    "four":             ("number",               "Four."),
    "no_gesture":       ("none",                 ""),     # natural hand pose, no command
}

SILENT_INTENTS = {"none", "ignore"}
URGENT_INTENTS = {"medical_alert", "call_request"}


def intent_of(gesture: str) -> str:
    return GESTURE_INTENTS.get(gesture, ("unknown", ""))[0]


def phrase_of(gesture: str) -> str:
    return GESTURE_INTENTS.get(gesture, ("unknown", ""))[1]
