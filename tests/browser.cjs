const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const fs = require("node:fs/promises");

async function test() {
  const browser = await chromium.launch({channel:process.env.BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:960}});
    const errors = [];
    page.on("pageerror",error=>errors.push(error.message));
    page.on("request",r=>{if(/^https?:/.test(r.url())) errors.push(r.url())});
    page.setDefaultTimeout(8000);
    await page.goto(pathToFileURL("build/site/index.html").href);
    assert.equal(await page.locator("#predictions .row").count(),6);
    await page.selectOption("#kind","mask");
    await page.fill("#level","100");
    await page.waitForFunction(()=>noisy.every(value=>value===0));
    await page.click("#reset");
    await page.click("#explain");
    assert.equal(await page.locator("#classes button").count(),5);
    await page.click("#useClean");
    await page.locator("#classes button").nth(1).click();
    assert.match(await page.innerText("#overlay"),/Grad-CAM · 3/);
    for(let i=0;i<6;i++){
      await page.locator("#flow button").nth(i).click();
      if(i<4){
        await page.locator("#channels button").first().click();
        await page.locator("#images canvas").first().click();
        await page.keyboard.press("ArrowRight");
        assert.match(await page.innerText("#fieldHelp"),new RegExp([5,6,14,16][i]+" ×"));
      }
    }
    await page.click("#space");
    await page.selectOption("#projection","t-SNE");
    assert.equal(await page.locator("#plot [data-id]").count(),500);
    await page.selectOption("#projection","PCA");
    await page.click("#errors");
    await page.locator("#cases button").first().click();
    await page.locator("#recons button").nth(1).click();
    assert.equal(await page.locator("#large canvas").count(),4);
    await page.click("#close");
    await page.click('[data-mode="draw"]');
    const box=await page.locator("#digit").boundingBox();
    await page.mouse.move(box.x+110,box.y+35);
    await page.mouse.down();
    await page.mouse.move(box.x+105,box.y+198,{steps:16});
    await page.mouse.up();
    await page.waitForFunction(()=>!!clean);
    const png=await page.locator("#digit").screenshot();
    await page.click("#undo");
    assert(await page.isDisabled("#save"));
    await page.click('[data-mode="upload"]');
    await page.setInputFiles("#file",{name:"one.png",mimeType:"image/png",buffer:png});
    await page.waitForFunction(()=>!!clean);
    const [download]=await Promise.all([page.waitForEvent("download"),page.click("#save")]);
    const record=JSON.parse(await fs.readFile(await download.path(),"utf8"));
    assert.equal(record.mode,"upload");
    assert.equal(Object.keys(record.models).length,6);
    await page.click("#bench");
    await page.selectOption("#operation","sgd_step");
    assert.match(await page.innerText("#speed"),/3.86/);
    await page.setViewportSize({width:390,height:844});
    for(const name of ["play","explain","space","bench"]){
      await page.click("#"+name);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),name);
    }
    assert.deepEqual(errors,[]);
    console.log("Offline dashboard passed desktop and mobile checks.");
  } finally {
    await browser.close();
  }
}
test().catch(error=>{console.error(error);process.exitCode=1});
