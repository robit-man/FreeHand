from dataclasses import replace

from fakes import FakeResponses, call, say
from freehand import goals, session
from repl_driver import Driver, wait_until


def stored_goal(directory, objective, **changes):
    state = goals.GoalFile(directory)
    assert state.acquire()
    goal = replace(goals.Goal.start(objective), **changes)
    state.save(goal)
    state.close()
    return goal


def test_goal_keeps_working_until_a_reply_cites_evidence(tmp_path):
    model = FakeResponses([
        [call("bash", 1, command="printf 'ready\\n' > result.txt")],
        [say("The artifact is written. I still need to verify it.")],
        [call("bash", 2, command="test \"$(cat result.txt)\" = ready && echo verified")],
        [say("The file contains the expected result.\nGOAL COMPLETE: The content check passed.")],
        [say("Ordinary turn.")],
    ])
    session.save_setting("api_base", model.url)
    directory = session.create(tmp_path, interactive=True)
    driver = Driver(directory, tmp_path)
    try:
        driver.send("/goal Write result.txt and verify its contents\r")
        wait_until(lambda: "Goal complete" in driver.out, what="goal completion")
        driver.wait_idle()
        state = goals.GoalFile(directory).load()
        assert state.status == "complete" and state.turns == 2 and not state.in_flight
        assert state.detail == "The content check passed."
        assert (tmp_path / "result.txt").read_text() == "ready\n"
        assert len(model.requests) == 4
        assert "Write result.txt and verify its contents" in str(model.requests[0]["input"])
        driver.turn("a regular message")
        assert len(model.requests) == 5
        driver.send("/goal clear\r")
        wait_until(lambda: "Goal cleared" in driver.out)
        assert goals.GoalFile(directory).load() is None
    finally:
        driver.quit()
        model.close()


def test_goal_respects_a_draft_and_pauses_on_a_turn_without_tools(tmp_path):
    model = FakeResponses([
        [call("bash", 1, command="touch started; while [ ! -e release ]; do sleep 0.05; done")],
        [say("First step done.")],
        [say("I would need to inspect the files before going further.")],
    ])
    session.save_setting("api_base", model.url)
    directory = session.create(tmp_path, interactive=True)
    driver = Driver(directory, tmp_path)
    try:
        driver.send("/goal Inspect the project\r")
        wait_until(lambda: (tmp_path / "started").exists(), what="goal command")
        driver.send("my draft")
        wait_until(lambda: driver.app.prompt.buffer.text == "my draft", what="draft")
        (tmp_path / "release").touch()
        driver.wait_idle()
        assert len(model.requests) == 2 and driver.app.prompt.buffer.text == "my draft"
        assert goals.GoalFile(directory).load().status == "active"
        driver.send("\x03")
        wait_until(lambda: "The last turn used no tools" in driver.out, what="idle guard")
        driver.wait_idle()
        assert len(model.requests) == 3
        assert goals.GoalFile(directory).load().status == "paused"
    finally:
        (tmp_path / "release").touch()
        driver.quit()
        model.close()


def test_goal_recovery_budget_and_blocked_state(tmp_path):
    model = FakeResponses([
        [call("bash", 1, command="echo checked")],
        [say("One more step is required.")],
        [say("GOAL BLOCKED: Please provide the expected value.")],
    ])
    session.save_setting("api_base", model.url)
    directory = session.create(tmp_path, interactive=True)
    stored_goal(directory, "Check the expected value", in_flight=True, turns=1, budget=2)
    driver = Driver(directory, tmp_path)
    try:
        state = goals.GoalFile(directory).load()
        assert state.status == "paused" and not state.in_flight and state.turns == 1
        assert model.requests == []
        driver.send("/goal resume\r")
        wait_until(lambda: "Goal budget-limited" in driver.out, what="budget limit")
        driver.wait_idle()
        driver.send("/goal resume\r")
        wait_until(lambda: "Increase the turn budget" in driver.out)
        assert len(model.requests) == 2
        driver.send("/goal budget 3\r")
        wait_until(lambda: goals.GoalFile(directory).load().budget == 3)
        driver.send("/goal resume\r")
        wait_until(lambda: "Goal blocked" in driver.out, what="model blocker")
        driver.wait_idle()
        state = goals.GoalFile(directory).load()
        assert state.status == "blocked" and state.detail == "Please provide the expected value."
    finally:
        driver.quit()
        model.close()


def test_interrupt_pauses_and_releases_goal_on_exit(tmp_path):
    model = FakeResponses([[call("bash", 1, command="touch started; sleep 30")]])
    session.save_setting("api_base", model.url)
    directory = session.create(tmp_path, interactive=True)
    driver = Driver(directory, tmp_path)
    try:
        driver.send("/goal Run a long command\r")
        wait_until(lambda: (tmp_path / "started").exists(), what="goal command")
        peer = goals.GoalFile(directory)
        assert not peer.acquire()
        driver.send("\x1b")
        driver.wait_idle()
        state = peer.load()
        assert state.status == "paused" and state.detail == "Interrupted by the user."
        assert not state.in_flight and len(model.requests) == 1
    finally:
        driver.quit()
        model.close()
    assert peer.acquire()
    peer.close()


def test_pause_lets_current_turn_finish_and_user_can_resume(tmp_path):
    model = FakeResponses([
        [call("bash", 1, command="touch started; while [ ! -e release ]; do sleep 0.05; done")],
        [say("Work is ready to check.")],
        [say("GOAL COMPLETE: The existing command produced the expected artifact.")],
    ])
    session.save_setting("api_base", model.url)
    directory = session.create(tmp_path, interactive=True)
    driver = Driver(directory, tmp_path)
    try:
        driver.send("/goal Check the results\r")
        wait_until(lambda: (tmp_path / "started").exists(), what="goal command")
        driver.send("/goal pause\r")
        wait_until(lambda: "Paused by the user" in driver.out, what="pause command")
        assert driver.app.busy and len(model.requests) == 1
        (tmp_path / "release").touch()
        driver.wait_idle()
        state = goals.GoalFile(directory).load()
        assert state.status == "paused" and not state.in_flight and len(model.requests) == 2
        driver.send("/goal resume\r")
        wait_until(lambda: "Goal complete" in driver.out, what="resumed work")
        driver.wait_idle()
        assert len(model.requests) == 3
    finally:
        (tmp_path / "release").touch()
        driver.quit()
        model.close()
