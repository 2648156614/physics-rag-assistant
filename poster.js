/* 展示首页使用真实DOM，体验区继续使用现有上传、检索及流式接口。 */
const originalHeader=document.querySelector('header');
originalHeader.innerHTML='<a class="brand" href="#top"><span class="atom">⚛</span> 大学物理 · AI助教</a><nav><a href="#features">项目介绍</a><a href="#how">工作原理</a><a class="nav-start" href="#experience">开始体验 ↗</a></nav>';
const poster=document.createElement('div');poster.id='top';
poster.innerHTML=`
<section class="hero">
 <div class="hero-grid"></div><div class="hero-inner">
 <div class="hero-copy"><span class="eyebrow">PHYSICS × ARTIFICIAL INTELLIGENCE</span><h1>让大学物理，<br><em>从疑问到理解。</em></h1><div class="hero-rule"></div><p>结合课程资料回答，提供来源供核对。<br>让抽象概念，变成清晰的下一步。</p><div class="hero-actions"><a class="primary" href="#experience">开始体验 <span>→</span></a><a class="secondary" href="#how">了解工作原理</a></div><div class="hero-tags"><span>本地语义检索</span><span>DeepSeek 驱动</span><span>流式回答</span></div></div>
 <div class="orbit-scene" aria-label="圆周运动示意：速度沿切线，加速度指向圆心">
 <span class="floating-equation eq-one">aₙ = v² / r</span><span class="floating-equation eq-two">v = rω</span>
 <svg viewBox="0 0 360 360" role="img" aria-label="小球位于圆的右上方；绿色速度箭头指向左上方，红色加速度箭头指向圆心">
 <defs><radialGradient id="ball"><stop offset="0" stop-color="#fff4d8"/><stop offset=".4" stop-color="#ddb881"/><stop offset="1" stop-color="#715d47"/></radialGradient><marker id="greenArrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#8ce7b6"/></marker><marker id="redArrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#ff805f"/></marker></defs>
 <circle cx="180" cy="180" r="112" fill="none" stroke="#d9c5a0" stroke-width="1.5"/><circle cx="180" cy="180" r="137" fill="none" stroke="#80c7ff" stroke-opacity=".12" stroke-dasharray="3 9"/>
 <path d="M101 259L259 101" stroke="#d4e6ef" stroke-dasharray="5 6"/><line x1="259" y1="101" x2="192" y2="34" stroke="#8ce7b6" stroke-width="3" marker-end="url(#greenArrow)"/>
 <line x1="259" y1="101" x2="196" y2="164" stroke="#ff805f" stroke-width="3" marker-end="url(#redArrow)"/>
 <circle cx="180" cy="180" r="5" fill="#a5e7ff"/><circle cx="259" cy="101" r="15" fill="url(#ball)"/>
 <text x="192" y="26" fill="#8ce7b6" font-size="24" font-style="italic">v</text><text x="229" y="172" fill="#ff805f" font-size="23">aₙ</text><text x="185" y="206" fill="#dbeef5" font-size="21">O</text><text x="121" y="238" fill="#dbeef5" font-size="21" font-style="italic">r</text>
 </svg><span class="orbit-caption">速度沿切线 · 加速度指向圆心</span></div>
 <div class="example-dialog"><div class="example-heading">示例对话 <span>概念解释</span></div><div class="example-label">学生</div><div class="example-question">匀速圆周运动的速率不变，<br>为什么还有加速度？</div><div class="example-label assistant-label">AI 助教</div><p>因为速度不仅有大小，还有方向。匀速圆周运动的速度方向不断变化，因此存在指向圆心的加速度。</p><div class="example-formula">aₙ = v² / r</div><div class="example-note">方向：指向圆心<br>作用：改变速度方向</div><small>此处为原理示例，实际回答请在下方体验。</small></div>
 </div><div class="hero-bottom">01 / 从课件出发 <span>SCROLL TO EXPLORE ↓</span></div>
</section>
<section class="display-section" id="features"><div class="section-heading"><h2>核心功能</h2><p>围绕大学物理课程，让知识更容易理解。</p><span>PHYSICS</span></div>
<div class="feature-grid"><article class="feature-card"><span class="feature-number">01.</span><div class="feature-symbol">▤</div><h3>课程资料问答</h3><p>上传课程 PDF，检索相关内容后回答，聚焦你的课件与知识点。</p><button data-question="位移和路程有什么区别？请给出例子和资料来源。">立即体验 →</button></article><article class="feature-card"><span class="feature-number">02.</span><div class="feature-symbol">⌕</div><h3>带来源的解释</h3><p>提供课件名称、页码和检索范围，方便你回到原文核对解释与公式。</p><button data-question="匀速圆周运动为什么还有加速度？请说明公式并标注资料来源。">立即体验 →</button></article><article class="feature-card"><span class="feature-number">03.</span><div class="feature-symbol">◷</div><h3>按时间安排复习</h3><p>根据你提供的学习时间和薄弱知识点，结合课程资料给出复习建议。</p><button data-question="我只有30分钟，分不清速度与加速度，请结合课件安排复习顺序。">立即体验 →</button></article></div></section>
<section class="display-section how-section" id="how"><div class="section-heading"><h2>工作原理</h2><p>本地检索课程内容，大模型组织回答。</p></div><div class="steps"><article><span>▤</span><h3>1. 上传课程 PDF</h3><p>提取文字，保留文件名与页码</p></article><article><span>▦</span><h3>2. 本地向量化</h3><p>切分片段，生成并保存向量</p></article><article><span>⌕</span><h3>3. 检索相关片段</h3><p>语义与关键词检索共同筛选</p></article><article><span>✧</span><h3>4. DeepSeek 生成回答</h3><p>根据检索资料，逐段显示回答</p></article></div><p class="privacy-note">向量化在本机完成；提问时，相关课件片段会发送至 DeepSeek。公式、引用与结论仍需核对。</p></section>
<section class="experience-heading" id="experience"><span class="eyebrow">TRY IT LIVE</span><h2>立即体验</h2><p>上传你的大学物理课件，从一个真实问题开始。</p></section>`;
const main=document.querySelector('main');main.before(poster);main.classList.add('live-workspace');
const footer=document.createElement('footer');footer.innerHTML='大学物理 · AI助教 <span>课程资料驱动的学习演示 · PDF / RAG / DeepSeek</span>';main.after(footer);
poster.querySelectorAll('[data-question]').forEach(button=>button.onclick=()=>{document.querySelector('#question').value=button.dataset.question;document.querySelector('#experience').scrollIntoView({behavior:'smooth'});document.querySelector('#question').focus({preventScroll:true})});
