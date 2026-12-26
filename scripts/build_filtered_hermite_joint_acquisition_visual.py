#!/usr/bin/env python3
"""Build a joint functional-order / temporal-pole acquisition plot."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import argparse
import json
from pathlib import Path


CONDITIONS = [
    ("tanh_rate", "Tanh · rate"),
    ("tanh_voltage", "Tanh · voltage"),
    ("residual_quadratic_rate", "Quadratic · rate"),
    ("residual_quadratic_voltage", "Quadratic · voltage"),
    ("relu_rate", "ReLU · rate"),
    ("relu_voltage", "ReLU · voltage"),
    ("linear", "Linear"),
]

SNAPSHOT_STEPS = {100, 500, 1000, 2000, 5000}


def _number(value, digits=4):
    return None if value is None else round(float(value), digits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = json.loads(args.summary.read_text())
    condition_index = {condition: index for index, (condition, _) in enumerate(CONDITIONS)}
    runs = {record["condition"]: record for record in source["run_summary"]}
    condition_data = [
        {
            "id": condition,
            "label": label,
            "stable": runs[condition]["n_success"],
            "attempted": runs[condition]["n_total"],
        }
        for condition, label in CONDITIONS
    ]

    order = []
    for record in source["order_trajectory_summary"]:
        if record["condition"] in condition_index:
            order.append(
                [
                    condition_index[record["condition"]],
                    int(record["order"]),
                    int(record["step"]),
                    _number(record["r_squared_mean"]),
                    _number(record["r_squared_sem"]),
                ]
            )

    pole = []
    for record in source["pole_trajectory_summary"]:
        if record["condition"] in condition_index:
            pole.append(
                [
                    condition_index[record["condition"]],
                    _number(record["pole"], 2),
                    int(record["step"]),
                    _number(record["r_squared_mean"]),
                    _number(record["r_squared_sem"]),
                ]
            )

    snapshots = []
    for record in source["cell_trajectory_summary"]:
        if (
            record["condition"] in condition_index
            and int(record["step"]) in SNAPSHOT_STEPS
        ):
            snapshots.append(
                [
                    condition_index[record["condition"]],
                    int(record["step"]),
                    int(record["order"]),
                    _number(record["pole"], 2),
                    _number(record["r_squared_mean"]),
                    _number(record["r_squared_sem"]),
                    int(record["n_seeds"]),
                ]
            )

    acquisition = []
    for record in source["channel_summary"]:
        if record["condition"] in condition_index:
            acquisition.append(
                [
                    condition_index[record["condition"]],
                    int(record["order"]),
                    _number(record["pole"], 2),
                    _number(record["acquisition_step_mean"], 1),
                    _number(record["acquisition_fraction"], 3),
                    int(record["n"]),
                ]
            )

    data = json.dumps(
        {
            "conditions": condition_data,
            "snapshotSteps": sorted(SNAPSHOT_STEPS),
            "order": order,
            "pole": pole,
            "snapshots": snapshots,
            "acquisition": acquisition,
        },
        separators=(",", ":"),
        allow_nan=False,
    )

    fragment = f'''<div id="filtered-hermite-joint-acquisition-v1" class="fhj-root">
  <h2>Joint acquisition of functional order and temporal pole</h2>
  <div class="viz-controls">
    <label class="form-label" for="fhj-condition">RNN condition</label>
    <select id="fhj-condition" class="form-select" data-condition-select></select>
    <span class="text-small text-muted" data-stable-count></span>
  </div>

  <h3>R² across the q × r task grid</h3>
  <div class="fhj-snapshot-grid" data-snapshot-grid></div>

  <div class="fhj-lower-grid">
    <section class="fhj-plot" data-order-panel>
      <h3>Functional-order acquisition</h3>
      <div class="viz-row text-small" data-order-legend></div>
      <svg role="img" aria-label="Validation R squared through training, averaged across temporal poles for each Hermite order"></svg>
    </section>
    <section class="fhj-plot" data-pole-panel>
      <h3>Temporal-pole acquisition</h3>
      <div class="viz-row text-small" data-pole-legend></div>
      <svg role="img" aria-label="Validation R squared through training, averaged across functional orders for each temporal pole"></svg>
    </section>
    <section class="fhj-plot fhj-acquisition" data-acquisition-panel>
      <h3>Acquisition step by task component</h3>
      <div class="text-small text-muted">First of 3 validations with R² ≥ 0.75 · label shows step and acquired/stable seeds</div>
      <svg role="img" aria-label="Optimizer step at which each functional-order and temporal-pole component reaches the acquisition threshold"></svg>
    </section>
  </div>
  <div class="tooltip" role="tooltip" aria-hidden="true"></div>

  <style>
    #filtered-hermite-joint-acquisition-v1 {{ position: relative; width: 100%; color: var(--foreground); }}
    #filtered-hermite-joint-acquisition-v1 .viz-controls {{ margin-block: 0.75rem 1rem; }}
    #filtered-hermite-joint-acquisition-v1 .fhj-snapshot-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.8rem; }}
    #filtered-hermite-joint-acquisition-v1 .fhj-lower-grid {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(16rem, 0.9fr); gap: 1.25rem; margin-top: 1.5rem; }}
    #filtered-hermite-joint-acquisition-v1 .fhj-plot {{ min-width: 0; }}
    #filtered-hermite-joint-acquisition-v1 .fhj-mini-title {{ margin-left: 3.4rem; margin-bottom: 0.2rem; }}
    #filtered-hermite-joint-acquisition-v1 svg {{ display: block; width: 100%; overflow: visible; }}
    #filtered-hermite-joint-acquisition-v1 svg text {{ fill: var(--foreground); }}
    #filtered-hermite-joint-acquisition-v1 .axis path,
    #filtered-hermite-joint-acquisition-v1 .axis line {{ stroke: var(--border); }}
    #filtered-hermite-joint-acquisition-v1 rect[data-chart-frame] {{ fill: none; stroke: var(--border); }}
    #filtered-hermite-joint-acquisition-v1 .tooltip {{ position: absolute; pointer-events: none; opacity: 0; z-index: 4; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); padding: 0.45rem 0.6rem; max-width: 17rem; }}
    @media (max-width: 900px) {{
      #filtered-hermite-joint-acquisition-v1 .fhj-snapshot-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
      #filtered-hermite-joint-acquisition-v1 .fhj-lower-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      #filtered-hermite-joint-acquisition-v1 .fhj-acquisition {{ grid-column: 1 / -1; }}
    }}
    @media (max-width: 520px) {{
      #filtered-hermite-joint-acquisition-v1 .fhj-snapshot-grid,
      #filtered-hermite-joint-acquisition-v1 .fhj-lower-grid {{ grid-template-columns: 1fr; }}
      #filtered-hermite-joint-acquisition-v1 .fhj-acquisition {{ grid-column: auto; }}
    }}
  </style>

  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {{
    const root = document.getElementById('filtered-hermite-joint-acquisition-v1');
    const DATA = {data};
    const select = root.querySelector('[data-condition-select]');
    const stableCount = root.querySelector('[data-stable-count]');
    const tooltip = root.querySelector('.tooltip');
    const computed = getComputedStyle(root);
    const token = name => computed.getPropertyValue(name).trim();
    const orderColors = [1,2,3,4].map(i => token(`--viz-series-${{i}}`));
    const poleColors = [1,2,3,4].map(i => token(`--viz-series-${{i}}`));
    const orders = [1,2,3,4];
    const poles = [0.5,0.8,0.95,0.99];
    const enabledOrders = new Set(orders);
    const enabledPoles = new Set(poles);
    let selectedCondition = 0;

    DATA.conditions.forEach((condition,index) => {{
      const option = document.createElement('option');
      option.value = String(index); option.textContent = condition.label;
      select.appendChild(option);
    }});

    const snapshotGrid = d3.select(root.querySelector('[data-snapshot-grid]'));
    DATA.snapshotSteps.forEach(step => {{
      const facet = snapshotGrid.append('section').attr('class','fhj-plot').attr('data-step',step);
      facet.append('h3').attr('class','fhj-mini-title').text(`step ${{d3.format(',')(step)}}`);
      facet.append('svg').attr('role','img').attr('aria-label',`Task-component R squared at optimizer step ${{step}}`);
    }});

    function makeLegend(container, values, labels, colors, enabled, redraw) {{
      const host = d3.select(container);
      values.forEach((value,index) => {{
        const button = host.append('button').attr('type','button').attr('class','btn btn-ghost').attr('aria-pressed','true');
        button.append('span').style('color',colors[index]).text('━ ');
        button.append('span').text(labels[index]);
        button.on('click', () => {{
          enabled.has(value) ? enabled.delete(value) : enabled.add(value);
          button.attr('aria-pressed',enabled.has(value)?'true':'false');
          redraw();
        }});
      }});
    }}
    makeLegend(root.querySelector('[data-order-legend]'),orders,orders.map(q=>`q=${{q}}`),orderColors,enabledOrders,drawOrder);
    makeLegend(root.querySelector('[data-pole-legend]'),poles,poles.map(r=>`r=${{r}}`),poleColors,enabledPoles,drawPole);

    function showTip(event,html) {{
      const box=root.getBoundingClientRect(); tooltip.innerHTML=html; tooltip.style.opacity=1; tooltip.setAttribute('aria-hidden','false');
      const left=Math.min(event.clientX-box.left+12,root.clientWidth-tooltip.offsetWidth-4);
      tooltip.style.left=`${{Math.max(4,left)}}px`; tooltip.style.top=`${{event.clientY-box.top+12}}px`;
    }}
    function hideTip() {{ tooltip.style.opacity=0; tooltip.setAttribute('aria-hidden','true'); }}

    function snapshotRecords(step) {{
      return DATA.snapshots.filter(d=>d[0]===selectedCondition && d[1]===step).map(d=>({{q:d[2],r:d[3],mean:d[4],sem:d[5],n:d[6]}}));
    }}
    function drawSnapshot(node) {{
      const step=+node.dataset.step, values=snapshotRecords(step);
      const width=Math.max(170,node.clientWidth),height=Math.max(178,Math.min(215,width*.98));
      const margin={{top:5,right:6,bottom:38,left:48}},innerW=width-margin.left-margin.right,innerH=height-margin.top-margin.bottom;
      const svg=d3.select(node).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`); svg.selectAll('*').remove();
      svg.append('title').text(`Mean validation R squared at optimizer step ${{step}}`);
      const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
      const x=d3.scaleBand().domain(poles).range([0,innerW]).padding(.06),y=d3.scaleBand().domain(orders).range([0,innerH]).padding(.06);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      g.selectAll('rect.cell').data(values,d=>`${{d.q}}-${{d.r}}`).join('rect').attr('class','cell')
        .attr('x',d=>x(d.r)).attr('y',d=>y(d.q)).attr('width',x.bandwidth()).attr('height',y.bandwidth())
        .attr('fill',token('--viz-series-1')).attr('fill-opacity',d=>.08+.72*Math.max(0,Math.min(1,d.mean)))
        .attr('data-tooltip',d=>`q=${{d.q}}, r=${{d.r}} · R²=${{d.mean.toFixed(3)}} ± ${{d.sem.toFixed(3)}} · n=${{d.n}}`);
      if(x.bandwidth()>=26 && y.bandwidth()>=23) {{
        g.selectAll('text.cell-value').data(values,d=>`${{d.q}}-${{d.r}}`).join('text').attr('class','cell-value text-small')
          .attr('x',d=>x(d.r)+x.bandwidth()/2).attr('y',d=>y(d.q)+y.bandwidth()/2+4).attr('text-anchor','middle').text(d=>d3.format('.2f')(d.mean));
      }}
      g.append('g').attr('class','axis text-small').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).tickSizeOuter(0));
      g.append('g').attr('class','axis text-small').call(d3.axisLeft(y).tickSizeOuter(0));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+34).attr('text-anchor','middle').text('pole r');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-35).attr('text-anchor','middle').text('order q');
    }}
    function drawSnapshots() {{ root.querySelectorAll('[data-snapshot-grid] [data-step]').forEach(drawSnapshot); }}

    function unpackMarginal(kind) {{
      const source=kind==='order'?DATA.order:DATA.pole;
      return source.filter(d=>d[0]===selectedCondition).map(d=>({{series:d[1],step:d[2],mean:d[3],sem:d[4]}}));
    }}
    function interpolate(series,xValue) {{
      if(!series.length)return null;
      const i=d3.bisector(d=>d.step).center(series,xValue),a=series[Math.max(0,Math.min(series.length-1,i))];
      const b=series[a.step<=xValue?Math.min(series.length-1,i+1):Math.max(0,i-1)];
      if(!b||a.step===b.step)return a.mean; const t=(xValue-a.step)/(b.step-a.step); return a.mean+t*(b.mean-a.mean);
    }}
    function drawMarginal(panel,kind,seriesValues,colors,enabled,yLabel) {{
      const all=unpackMarginal(kind),width=Math.max(300,panel.clientWidth),height=305;
      const margin={{top:8,right:16,bottom:45,left:66}},innerW=width-margin.left-margin.right,innerH=height-margin.top-margin.bottom;
      const extentY=d3.extent(all.flatMap(d=>[d.mean-d.sem,d.mean+d.sem,.75])); const pad=Math.max(.04,(extentY[1]-extentY[0])*.06);
      const x=d3.scaleLinear().domain(d3.extent(all,d=>d.step)).nice().range([0,innerW]);
      const y=d3.scaleLinear().domain([Math.max(-.1,extentY[0]-pad),Math.min(1.05,extentY[1]+pad)]).range([innerH,0]);
      const svg=d3.select(panel).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`);svg.selectAll('*').remove();
      svg.append('title').text(yLabel);
      const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      g.append('line').attr('x1',0).attr('x2',innerW).attr('y1',y(.75)).attr('y2',y(.75)).attr('stroke',token('--border')).attr('stroke-dasharray','4 4');
      seriesValues.forEach((value,index)=>{{
        if(!enabled.has(value))return; const series=all.filter(d=>d.series===value).sort((a,b)=>a.step-b.step);
        g.append('path').datum(series).attr('fill',colors[index]).attr('fill-opacity',.13)
          .attr('d',d3.area().x(d=>x(d.step)).y0(d=>y(d.mean-d.sem)).y1(d=>y(d.mean+d.sem)));
        g.append('path').datum(series).attr('fill','none').attr('stroke',colors[index]).attr('stroke-width',2)
          .attr('d',d3.line().x(d=>x(d.step)).y(d=>y(d.mean)));
      }});
      g.append('g').attr('class','axis text-small').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).ticks(width<380?4:6).tickFormat(d3.format('~s')));
      g.append('g').attr('class','axis text-small').call(d3.axisLeft(y).ticks(5));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+39).attr('text-anchor','middle').text('optimizer step');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-47).attr('text-anchor','middle').text('mean validation R²');
      const hover=g.append('g').style('display','none'),guide=hover.append('line').attr('data-chart-hover-guide','').attr('y1',0).attr('y2',innerH).attr('stroke',token('--foreground')).attr('stroke-opacity',.35);
      const markers=new Map(); seriesValues.forEach((value,index)=>markers.set(value,hover.append('circle').attr('data-chart-hover-marker','').attr('r',3.5).attr('fill',colors[index])));
      g.append('rect').attr('data-chart-hit','').attr('data-chart-hover-overlay','cross-series').attr('width',innerW).attr('height',innerH).attr('fill','transparent')
        .on('pointermove',event=>{{
          const [px]=d3.pointer(event),step=x.invert(px);guide.attr('x1',px).attr('x2',px);hover.style('display',null);const rows=[];
          seriesValues.forEach((value,index)=>{{
            const series=all.filter(d=>d.series===value).sort((a,b)=>a.step-b.step),estimate=enabled.has(value)?interpolate(series,step):null;
            markers.get(value).style('display',estimate===null?'none':null).attr('cx',px).attr('cy',estimate===null?0:y(estimate));
            if(estimate!==null)rows.push(`<span style="color:${{colors[index]}}">${{kind==='order'?'q':'r'}}=${{value}}</span>: ${{estimate.toFixed(3)}}`);
          }});
          showTip(event,`step ≈ ${{d3.format(',')(Math.round(step))}}<br>${{rows.join('<br>')}}`);
        }}).on('pointerleave',()=>{{hover.style('display','none');hideTip();}});
    }}
    function drawOrder() {{drawMarginal(root.querySelector('[data-order-panel]'),'order',orders,orderColors,enabledOrders,'Functional-order acquisition through training');}}
    function drawPole() {{drawMarginal(root.querySelector('[data-pole-panel]'),'pole',poles,poleColors,enabledPoles,'Temporal-pole acquisition through training');}}

    function acquisitionRecords() {{return DATA.acquisition.filter(d=>d[0]===selectedCondition).map(d=>({{q:d[1],r:d[2],step:d[3],fraction:d[4],n:d[5]}}));}}
    function drawAcquisition() {{
      const panel=root.querySelector('[data-acquisition-panel]'),values=acquisitionRecords(),width=Math.max(270,panel.clientWidth),height=305;
      const margin={{top:8,right:12,bottom:45,left:66}},innerW=width-margin.left-margin.right,innerH=height-margin.top-margin.bottom;
      const svg=d3.select(panel).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`);svg.selectAll('*').remove();svg.append('title').text('Acquisition step for every order and pole combination');
      const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`),x=d3.scaleBand().domain(poles).range([0,innerW]).padding(.06),y=d3.scaleBand().domain(orders).range([0,innerH]).padding(.06);
      const finite=values.filter(d=>d.step!==null).map(d=>d.step),domain=d3.extent(finite),opacity=d3.scaleLinear().domain(domain).range([.72,.16]);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      g.selectAll('rect.cell').data(values,d=>`${{d.q}}-${{d.r}}`).join('rect').attr('class','cell').attr('x',d=>x(d.r)).attr('y',d=>y(d.q)).attr('width',x.bandwidth()).attr('height',y.bandwidth())
        .attr('fill',d=>d.step===null?token('--muted'):token('--viz-series-5')).attr('fill-opacity',d=>d.step===null?.18:opacity(d.step))
        .attr('data-tooltip',d=>{{const acquired=Math.round(d.fraction*d.n);return `q=${{d.q}}, r=${{d.r}} · ${{d.step===null?'not acquired':`mean step ${{d3.format(',')(d.step)}}`}} · ${{acquired}}/${{d.n}} seeds`;}});
      const labels=g.selectAll('text.cell-label').data(values,d=>`${{d.q}}-${{d.r}}`).join('text').attr('class','cell-label text-small').attr('x',d=>x(d.r)+x.bandwidth()/2).attr('y',d=>y(d.q)+y.bandwidth()/2-2).attr('text-anchor','middle');
      labels.append('tspan').attr('x',d=>x(d.r)+x.bandwidth()/2).text(d=>d.step===null?'—':d3.format('~s')(d.step));
      labels.append('tspan').attr('x',d=>x(d.r)+x.bandwidth()/2).attr('dy','1.05em').text(d=>`${{Math.round(d.fraction*d.n)}}/${{d.n}}`);
      g.append('g').attr('class','axis text-small').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).tickSizeOuter(0));
      g.append('g').attr('class','axis text-small').call(d3.axisLeft(y).tickSizeOuter(0));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+39).attr('text-anchor','middle').text('temporal pole r');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-47).attr('text-anchor','middle').text('functional order q');
    }}

    function drawAll() {{
      const condition=DATA.conditions[selectedCondition];stableCount.textContent=`${{condition.stable}}/${{condition.attempted}} stable seeds`;
      drawSnapshots();drawOrder();drawPole();drawAcquisition();
    }}
    select.addEventListener('change',()=>{{selectedCondition=+select.value;drawAll();}});
    drawAll();
    const observer=new ResizeObserver(drawAll);observer.observe(root);
  }})();
  </script>
</div>
'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(fragment)
    print(f"wrote {args.output} ({len(fragment.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
