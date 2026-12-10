from voxwear.agent import VoxWearAgent, postprocess
from voxwear.environment import describe_detections
from voxwear.intents import GESTURE_INTENTS, intent_of, phrase_of


def g(name, conf=0.9):
    return {"gesture": name, "intent": intent_of(name), "phrase": phrase_of(name), "confidence": conf}


def test_every_hagrid_class_has_an_intent():
    import numpy as np
    import os
    path = "data/processed/hagrid_landmarks.npz"
    classes = list(np.load(path)["classes"]) if os.path.exists(path) else list(GESTURE_INTENTS)
    assert set(map(str, classes)) <= set(GESTURE_INTENTS)


def test_offline_agent_uses_environment():
    a = VoxWearAgent("offline")
    a.update_environment(describe_detections(["bottle", "person"], [900, 300], 1000))
    r = a.respond(gesture=g("grip"))
    assert "water" in r and "bottle on my right" in r


def test_medical_alert_escalates_with_memory():
    a = VoxWearAgent("offline")
    first = a.respond(gesture=g("fist"))
    second = a.respond(gesture=g("fist"))
    assert "help" in first.lower()
    assert "urgent" in second.lower()


def test_yes_answers_last_question():
    a = VoxWearAgent("offline")
    shown = a.respond(speech="Would you like some tea?")
    assert "asked" in shown
    assert a.respond(gesture=g("like")).startswith("Yes")


def test_silent_and_offensive_gestures_not_spoken():
    a = VoxWearAgent("offline")
    assert a.respond(gesture=g("no_gesture")) == ""
    assert a.respond(gesture=g("middle_finger")) == ""


def test_memory_is_bounded():
    a = VoxWearAgent("offline", memory_size=4)
    for _ in range(10):
        a.respond(gesture=g("palm"))
    assert len(a.memory) == 4


def test_llm_failure_falls_back_to_offline():
    a = VoxWearAgent("ollama:does-not-exist")
    import os
    os.environ["OLLAMA_URL"] = "http://127.0.0.1:9/api/chat"     # nothing listens here
    assert a.respond(gesture=g("palm")) == "Hello!"


def test_postprocess_brevity():
    assert postprocess("One. Two. Three.") == "One. Two."


def test_scene_description_grammar():
    s = describe_detections(["person", "person", "umbrella"], [10, 20, 500], 1000)
    assert "2 people on your left" in s and "an umbrella ahead" in s
    assert describe_detections([], [], 100).startswith("I don't see")
