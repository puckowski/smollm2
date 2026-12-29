import json
from pathlib import Path

import pytest

from smollm2_lora.browser_reward import _visible_color_count

playwright = pytest.importorskip("playwright.sync_api")

PROBES = [
    "scene,swing,moving,still",
    "scene,rows",
    "scene,train,markers",
    "scene,bands",
    "scene,ring,dots",
    "scene,left,right",
    "scene,tiles",
    "scene,coins",
    "scene,heights,bars",
    "scene,positions,shapes",
    "scene,shape",
    "scene,sphere",
    "scene,first,second,rings",
    "scene,cubes",
    "scene,group,boxes",
    "scene,flower,petals",
]


def test_v6_examples_render_and_behave():
    records = [
        json.loads(line)
        for line in Path("data/reasoning-three-v6.jsonl").read_text(encoding="utf-8").splitlines()
    ][113:]
    assert len(records) == len(PROBES) == 16
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True)
        try:
            for index, (record, probe) in enumerate(zip(records, PROBES, strict=True)):
                page = browser.new_page(viewport={"width": 800, "height": 600})
                errors = []
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.on("console", lambda message, errors=errors: errors.append(message.text)
                        if message.type == "error" else None)
                page.on("requestfailed", lambda request, errors=errors: errors.append(request.url))
                html = record["messages"][2]["content"].split("\n\nHTML:\n", 1)[1]
                marker = "const clock=new THREE.Clock();"
                assert html.count(marker) == 1
                html = html.replace(marker, f"window.probe={{{probe}}};" + marker)
                page.set_content(html, wait_until="load", timeout=20000)
                page.wait_for_function("window.probe", timeout=20000)
                page.wait_for_timeout(250)
                assert _visible_color_count(page, page.locator("canvas")) >= 2, index
                def check(expression, page=page):
                    return page.evaluate("() => " + expression)
                if index == 0:
                    assert check("probe.moving.every(x=>x.parent===probe.swing)")
                    assert check("probe.still.every(x=>x.parent===probe.scene)")
                    before = check("probe.swing.rotation.z")
                    page.wait_for_timeout(300)
                    assert check("probe.swing.rotation.z") != before
                elif index == 1:
                    assert check("probe.rows.every(x=>x.parent===probe.scene && x.children.length===4)")
                    page.click("#swap")
                    assert check("!probe.rows[0].visible && probe.rows[1].visible")
                elif index == 2:
                    assert check("probe.train.parent===probe.scene && probe.train.children.length===3")
                    assert check("probe.markers.every(x=>x.parent===probe.scene)")
                    before = check("probe.train.position.x")
                    page.wait_for_timeout(300)
                    assert check("probe.train.position.x") != before
                elif index == 3:
                    assert check("probe.bands.every(x=>x.parent===probe.scene && x.children.length===4)")
                    page.wait_for_timeout(300)
                    assert check("probe.bands[0].position.x * probe.bands[1].position.x < 0")
                elif index == 4:
                    assert check("probe.ring.parent===probe.scene && probe.ring.children.length===6")
                    assert check("probe.dots.every(x=>x.parent===probe.scene)")
                    before = check("probe.ring.rotation.z")
                    page.wait_for_timeout(300)
                    assert check("probe.ring.rotation.z") > before
                elif index == 5:
                    assert check("probe.left.children.length===3 && probe.right.children.length===3")
                    page.click("#remove")
                    assert check("!probe.left.parent && probe.right.parent===probe.scene")
                elif index == 6:
                    assert check("probe.tiles.every(x=>x.parent===probe.scene)")
                    page.click("#remove")
                    assert check("probe.tiles.length===3 && probe.tiles.every(x=>x.parent===probe.scene)")
                    assert page.locator("#count").inner_text() == "3"
                elif index == 7:
                    assert check("probe.coins.every(x=>x.parent===probe.scene)")
                    page.click("#color")
                    assert check("probe.coins.every(x=>x.material.color.getHex()===0x66ccff)")
                elif index == 8:
                    assert check("probe.bars.length===4 && probe.bars.every((x,i)=>"
                                 "x.parent===probe.scene && x.geometry.parameters.height===probe.heights[i])")
                elif index == 9:
                    assert check("probe.shapes.length===4 && probe.shapes.every(x=>x.parent===probe.scene)")
                    before = check("probe.shapes[0].rotation.y")
                    page.wait_for_timeout(300)
                    assert check("probe.shapes[0].rotation.y") > before
                elif index == 10:
                    assert check("probe.shape.parent===probe.scene && "
                                 "probe.scene.children.filter(x=>x.isMesh).length===1")
                    before = check("probe.shape.rotation.y")
                    page.wait_for_timeout(300)
                    assert check("probe.shape.rotation.y") > before
                elif index == 11:
                    assert check("probe.sphere.parent===probe.scene")
                    page.click("#color")
                    assert check("probe.sphere.material.color.getHex()===0xff7755")
                elif index == 12:
                    assert check("probe.rings.every(x=>x.parent===probe.first)")
                    page.click("#move")
                    assert check("probe.first.children.length===0 && "
                                 "probe.rings.every(x=>x.parent===probe.second)")
                elif index == 13:
                    assert check("probe.cubes.every(x=>x.parent===probe.scene)")
                    page.mouse.click(400, 300)
                    assert page.locator("#status").inner_text() == "Hidden"
                    assert check("probe.cubes.filter(x=>!x.visible).length===1")
                elif index == 14:
                    assert check("probe.boxes.length===4 && probe.group.children.length===4")
                    page.click("#clear")
                    assert check("probe.boxes.length===0 && probe.group.children.length===0")
                    assert page.locator("#count").inner_text() == "0"
                elif index == 15:
                    assert check("probe.petals.every(x=>x.parent===probe.flower)")
                    before = check("[probe.flower.rotation.z,probe.petals[0].rotation.z]")
                    page.wait_for_timeout(300)
                    assert check("probe.flower.rotation.z") > before[0]
                    assert check("probe.petals[0].rotation.z") > before[1]
                page.set_viewport_size({"width": 650, "height": 500})
                page.wait_for_timeout(100)
                assert not errors, (index, errors)
                page.close()
        finally:
            browser.close()
