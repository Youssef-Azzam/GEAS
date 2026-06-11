const { chromium } = require('playwright-core');
const fs=require('fs'), path=require('path');
(async()=>{
 const browser=await chromium.connectOverCDP('http://127.0.0.1:9335');
 const ctx=browser.contexts()[0];
 const pages=ctx.pages();
 const page=pages[pages.length-1];
 await page.waitForTimeout(20000);
 const out='data/digital_twin_outputs/_manifests/kaggle_browser_probe'; fs.mkdirSync(out,{recursive:true});
 console.log('url', page.url()); console.log('title', await page.title());
 const text=await page.locator('body').innerText().catch(e=>String(e));
 fs.writeFileSync(path.join(out,'cdp_default_state.txt'), text.slice(0,10000));
 await page.screenshot({path:path.join(out,'cdp_default_state.png'), fullPage:true}).catch(()=>{});
 await browser.close();
})();
