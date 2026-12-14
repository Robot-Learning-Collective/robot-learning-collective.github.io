---
layout: default
homepage: true
title: Robot Learning Collective
description: Keeping physical AI open
og_image: /assets/winning-behavior-1k-challenge/RLC.jpeg
header_links:
  - text: Join Discord
    url: https://discord.gg/QD5ecmqU4R
  - text: Email us
    url: mailto:zaringleb@robotlearningcollective.org
---

<div class="home-intro">
  <p>We’re an independent community centred around London for people curious about robotics and physical AI. We learn together by reading papers and hacking robots. We value open discussion and always share our work so others can learn from it and build on it.</p>
</div>

<section class="home-section projects" aria-labelledby="projects-title">
  <div class="section-heading">
    <h2 id="projects-title">Our projects <span class="heading-emoji" aria-hidden="true">🚀</span></h2>
  </div>
  <article class="project-entry">
    <h3><a href="{{ '/behavior-1k-2026/' | relative_url }}">Behavior 2026 <span class="project-subtitle">(Outstanding Open Source Solution)</span></a></h3>
    <p>We took <strong>9th place</strong> in the Challenge this year, 1st among independent teams (CoRL 2026). This year the Challenge doubled in size, with 100 diverse household tasks. We pushed our VLA policy further and achieved promising results with the agentic approach. As always, everything we built is fully open: code, model, and analysis.</p>
  </article>
  <article class="project-entry">
    <h3><a href="{{ '/vla-0-smol.html' | relative_url }}">VLA-0-Smol</a></h3>
    <p>We present a compact VLA model that achieves a high score on simulation benchmarks with a clear recipe to reproduce results and a detailed ablation study showing the impact of key design choices.</p>
  </article>
  <article class="project-entry">
    <h3><a href="{{ '/winning-behavior-1k-challenge.html' | relative_url }}">Winning Behavior 1K Challenge</a></h3>
    <p>We took <strong>1st place</strong> in the NeurIPS 2025 BEHAVIOR Challenge, the largest VLA simulation competition. The task was to solve 50 diverse household activities by imitating human behavior. Everything we built is fully open, including the code, models, and analysis.</p>
  </article>
</section>

<section class="home-section paper-club" aria-labelledby="paper-club-title">
  <div class="section-heading">
    <h2 id="paper-club-title">Paper Club <span class="heading-emoji" aria-hidden="true">📚</span></h2>
    <a class="meetup-link" href="https://luma.com/calendar/cal-iUze3MMG6s9dXHP">Upcoming meetups on Luma <span aria-hidden="true">↗</span></a>
  </div>
  <p class="section-intro">We meet monthly to work through robotics papers together.</p>
  <ol class="session-list">
    {% for session in site.data.paper_club %}
    <li class="session-entry">
      <time datetime="{{ session.date }}">{{ session.date | date: '%-d %b %Y' }}</time>
      <div class="session-content">
        <h3>{{ session.title | escape }}</h3>
        <p class="session-description">{{ session.description | escape }}{% if session.resources.size > 0 %}&nbsp;<button class="materials-toggle" type="button" aria-expanded="false" aria-controls="session-materials-{{ forloop.index }}" aria-label="Show materials for {{ session.title | escape }}" title="Show materials" hidden><span aria-hidden="true">&hellip;</span></button>{% endif %}</p>
        <p class="session-presenter">{{ session.presenter | escape }}</p>
        <ul id="session-materials-{{ forloop.index }}" class="session-resources" aria-label="Resources for {{ session.title | escape }}">
          {% for resource in session.resources %}
          <li><a href="{{ resource.url | escape }}">{{ resource.label | escape }}</a></li>
          {% endfor %}
        </ul>
      </div>
    </li>
    {% endfor %}
  </ol>
</section>

<script src="{{ '/assets/home/home.js' | relative_url }}" defer></script>

<section class="community" aria-label="Photos from our meetups">
  <div class="photo-board" role="group" aria-label="Photos from our meetups">
    {% for photo in site.data.home_photos %}
    <a class="board-photo {{ photo.prominence }}" href="{{ photo.src | relative_url }}" style="--x: {{ photo.x }}; --y: {{ photo.y }}; --w: {{ photo.w }}; --angle: {{ photo.angle }}deg; --layer: {{ photo.layer }};" aria-label="{{ photo.alt | escape }} — view photo">
      <img src="{{ photo.src | relative_url }}" alt="{{ photo.alt | escape }}" width="{{ photo.width }}" height="{{ photo.height }}" loading="lazy" decoding="async" style="object-position: {{ photo.position | default: 'center' }};">
    </a>
    {% endfor %}
  </div>
</section>
