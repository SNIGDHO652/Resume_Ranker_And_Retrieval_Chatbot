from server.agent import answer, passages, score


def document(key, text):
    return {"name": "Resume · " + key, "id": key, "rows": list(passages(text))}


def test_open_sections_and_named_scope():
    first = document(
        "1",
        "Asha Rao\nTitle: Platform Engineer\nExperience\nDeveloper at A Ltd | Jan 2021 - Sep 2022\nEngineer at B Ltd | Oct 2022 – Present\nMajor Projects: Built a map.\fDeployed it globally.\nCommunity Initiatives:\nMentored students.",
    )
    second = document("2", "Lee Chen\nProjects\nBuilt a robot.")

    def ask(q):
        return answer([first, second], q, {})["hits"]

    assert ask("How many years of experience does Asha have?")[0]["duration"]
    hits = ask("Describe Asha's projects")
    assert [h["id"] for h in hits] == ["1"]
    assert {r["page"] for r in hits[0]["selected"]} == {1, 2}
    assert "Mentored" in ask("Community initiatives?")[0]["selected"][0]["quote"]
    assert ask("Which company did Asha work for?")[0]["person"] == "Asha Rao"
    assert ask("Asha's job title")[0]["selected"][0]["quote"] == "Platform Engineer"
    assert not ask("Do they use CUDA?")


def test_supported_coverage_only():
    a = document(
        "1",
        "Ada King\nLocation: Berlin\nJob Designation: Engineer\nAwards and Honors: Won a Python medal.\nSkills: No experience with CUDA.\nProjects: Built services using Amazon Web Services.",
    )
    r = score([a], "Ada Berlin Python AWS CUDA Engineer", {}, None)[0]
    assert r["missing"] == ["ada", "berlin", "cuda"]
    assert r["features"][2] == 0.5
    assert not answer([a], "Who knows CUDA?", {"1": [1] * len(a["rows"])})["hits"]
