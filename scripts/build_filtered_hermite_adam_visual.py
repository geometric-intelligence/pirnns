#!/usr/bin/env python3
"""Build the in-conversation filtered-Hermite Adam results visualization."""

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


MAIN_CONDITIONS = [
    "linear",
    "tanh_rate",
    "tanh_voltage",
    "residual_quadratic_rate",
    "residual_quadratic_voltage",
    "relu_rate",
    "relu_voltage",
]

LABELS = {
    "linear": "Linear",
    "tanh_rate": "Tanh · rate",
    "tanh_voltage": "Tanh · voltage",
    "residual_quadratic_rate": "Quadratic · rate",
    "residual_quadratic_voltage": "Quadratic · voltage",
    "relu_rate": "ReLU · rate",
    "relu_voltage": "ReLU · voltage",
}


def _rounded(record: dict) -> dict:
    return {
        key: round(value, 5) if isinstance(value, float) else value
        for key, value in record.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = json.loads(args.summary.read_text())
    run_summary = {
        record["condition"]: record
        for record in source["run_summary"]
        if record["condition"] in MAIN_CONDITIONS
    }
    heat = [
        _rounded(record)
        for record in source["channel_summary"]
        if record["condition"] in MAIN_CONDITIONS
    ]
    curves = [
        _rounded(record)
        for record in source["trajectory_summary"]
        if record["condition"] in MAIN_CONDITIONS
    ]

    gain = []
    for record in source["order_summary"]:
        condition = record["condition"]
        dynamics = None
        gain_value = None
        if condition == "tanh_rate_g0.2":
            dynamics, gain_value = "rate", 0.2
        elif condition == "tanh_rate":
            dynamics, gain_value = "rate", 0.85
        elif condition == "tanh_rate_g1.1":
            dynamics, gain_value = "rate", 1.1
        elif condition == "tanh_voltage_g0.2":
            dynamics, gain_value = "voltage", 0.2
        elif condition == "tanh_voltage":
            dynamics, gain_value = "voltage", 0.85
        elif condition == "tanh_voltage_g1.1":
            dynamics, gain_value = "voltage", 1.1
        if dynamics is not None:
            gain.append(
                _rounded(
                    {
                        "dynamics": dynamics,
                        "gain": gain_value,
                        "order": record["order"],
                        "mean": record["final_r_squared_mean"],
                        "sem": record["final_r_squared_sem"],
                    }
                )
            )

    payload = {
        "conditions": MAIN_CONDITIONS,
        "labels": LABELS,
        "runs": run_summary,
        "heat": heat,
        "curves": curves,
        "gain": gain,
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    fragment = f'''<div id="filtered-hermite-adam-v1" class="fh-viz">
  <h2>Filtered Hermite: functional order × temporal pole</h2>
  <div class="fh-section-title">Final validation R²</div>
  <div class="fh-heat-grid" data-heat-grid></div>
  <div class="fh-section-head">
    <div class="fh-section-title">Acquisition through optimization · poles averaged within seed</div>
    <div class="fh-order-legend" data-order-legend aria-label="Functional order visibility"></div>
  </div>
  <div class="fh-curve-grid" data-curve-grid></div>
  <div class="fh-section-title">Recurrent gain redistributes performance across orders</div>
  <div class="fh-gain-grid" data-gain-grid></div>
  <div class="tooltip" role="tooltip" aria-hidden="true"></div>
  <style>
    #filtered-hermite-adam-v1 {{ color: var(--foreground); font-family: var(--font-sans); width: 100%; }}
    #filtered-hermite-adam-v1 h2 {{ font-size: 18px; line-height: 1.25; margin: 0 0 16px; font-weight: 650; }}
    #filtered-hermite-adam-v1 .fh-section-title {{ font-size: 13px; font-weight: 650; margin: 18px 0 8px; }}
    #filtered-hermite-adam-v1 .fh-section-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 14px; flex-wrap: wrap; }}
    #filtered-hermite-adam-v1 .fh-heat-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px 16px; }}
    #filtered-hermite-adam-v1 .fh-curve-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 20px; }}
    #filtered-hermite-adam-v1 .fh-gain-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 20px; }}
    #filtered-hermite-adam-v1 .fh-facet {{ min-width: 0; }}
    #filtered-hermite-adam-v1 .fh-facet-title {{ font-size: 12px; font-weight: 600; margin: 0 0 3px 44px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    #filtered-hermite-adam-v1 svg {{ display: block; width: 100%; overflow: visible; }}
    #filtered-hermite-adam-v1 text {{ fill: var(--foreground); font-size: 12px; }}
    #filtered-hermite-adam-v1 .axis path, #filtered-hermite-adam-v1 .axis line {{ stroke: var(--border); }}
    #filtered-hermite-adam-v1 rect[data-chart-frame] {{ fill: none; stroke: var(--border); }}
    #filtered-hermite-adam-v1 .fh-order-legend {{ display: flex; flex-wrap: wrap; gap: 5px 13px; }}
    #filtered-hermite-adam-v1 .fh-order-legend button {{ appearance: none; background: transparent; border: 0; color: var(--foreground); font: inherit; font-size: 12px; padding: 2px 0; cursor: pointer; opacity: .42; }}
    #filtered-hermite-adam-v1 .fh-order-legend button[aria-pressed="true"] {{ opacity: 1; }}
    #filtered-hermite-adam-v1 .fh-order-legend .swatch {{ width: 10px; height: 3px; display: inline-block; margin-right: 5px; vertical-align: middle; }}
    #filtered-hermite-adam-v1 .tooltip {{ position: absolute; pointer-events: none; opacity: 0; z-index: 4; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); padding: 7px 9px; font-size: 12px; line-height: 1.35; max-width: 260px; }}
    @media (max-width: 800px) {{ #filtered-hermite-adam-v1 .fh-heat-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 520px) {{
      #filtered-hermite-adam-v1 .fh-heat-grid, #filtered-hermite-adam-v1 .fh-curve-grid, #filtered-hermite-adam-v1 .fh-gain-grid {{ grid-template-columns: 1fr; }}
      #filtered-hermite-adam-v1 .fh-facet-title {{ margin-left: 50px; }}
    }}
  </style>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {{
    const root = document.getElementById('filtered-hermite-adam-v1');
    const DATA = {data};
    const tooltip = root.querySelector('.tooltip');
    const computed = getComputedStyle(root);
    const token = name => computed.getPropertyValue(name).trim();
    const orderColors = [1,2,3,4].map(q => token(`--viz-series-${{q}}`));
    const enabled = new Set([1,2,3,4]);
    const fmt = d3.format('.2f');
    const stepsFmt = d3.format(',d');

    function showTip(event, html) {{
      const box = root.getBoundingClientRect();
      tooltip.innerHTML = html;
      tooltip.style.opacity = 1;
      tooltip.setAttribute('aria-hidden', 'false');
      const left = Math.min(event.clientX - box.left + 12, root.clientWidth - tooltip.offsetWidth - 4);
      tooltip.style.left = `${{Math.max(4,left)}}px`;
      tooltip.style.top = `${{event.clientY - box.top + 12}}px`;
    }}
    function hideTip() {{ tooltip.style.opacity = 0; tooltip.setAttribute('aria-hidden','true'); }}

    const legend = d3.select(root.querySelector('[data-order-legend]'));
    [1,2,3,4].forEach(q => {{
      const button = legend.append('button').attr('type','button').attr('aria-pressed','true');
      button.append('span').attr('class','swatch').style('background',orderColors[q-1]);
      button.append('span').text(`q=${{q}}`);
      button.on('click', () => {{
        enabled.has(q) ? enabled.delete(q) : enabled.add(q);
        button.attr('aria-pressed', enabled.has(q) ? 'true' : 'false');
        drawCurves(); drawGain();
      }});
    }});

    const heatGrid = d3.select(root.querySelector('[data-heat-grid]'));
    DATA.conditions.forEach(condition => {{
      const run = DATA.runs[condition];
      const facet = heatGrid.append('div').attr('class','fh-facet').attr('data-condition',condition);
      facet.append('div').attr('class','fh-facet-title')
        .text(`${{DATA.labels[condition]}} · ${{run.n_success}}/${{run.n_total}} stable`);
      facet.append('svg').attr('aria-label',`${{DATA.labels[condition]}} final R squared heatmap`);
    }});

    function drawHeatFacet(node) {{
      const condition = node.dataset.condition;
      const values = DATA.heat.filter(d => d.condition === condition);
      const width = Math.max(185, node.clientWidth);
      const height = Math.max(185, Math.min(235, width * .88));
      const margin = {{top: 7, right: 8, bottom: 38, left: 48}};
      const innerW = width-margin.left-margin.right, innerH=height-margin.top-margin.bottom;
      const svg = d3.select(node).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`);
      svg.selectAll('*').remove();
      const g = svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
      const x = d3.scaleBand().domain([0.5,0.8,0.95,0.99]).range([0,innerW]).padding(.06);
      const y = d3.scaleBand().domain([1,2,3,4]).range([0,innerH]).padding(.06);
      const color = d3.scaleSequential(d3.interpolateRgb(token('--border'),token('--viz-series-1'))).domain([0,1]);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      g.selectAll('rect.cell').data(values).join('rect').attr('class','cell')
        .attr('x',d=>x(d.pole)).attr('y',d=>y(d.order)).attr('width',x.bandwidth()).attr('height',y.bandwidth())
        .attr('fill',d=>color(Math.max(0,Math.min(1,d.final_r_squared_mean))))
        .on('pointermove',(event,d)=>showTip(event,`q=${{d.order}}, r=${{d.pole}}<br>R²=${{d.final_r_squared_mean.toFixed(3)}} ± ${{d.final_r_squared_sem.toFixed(3)}}<br>n=${{d.n}} stable seeds`))
        .on('pointerleave',hideTip);
      if (x.bandwidth() >= 31 && y.bandwidth() >= 24) {{
        g.selectAll('text.cell-value').data(values).join('text').attr('class','cell-value')
          .attr('x',d=>x(d.pole)+x.bandwidth()/2).attr('y',d=>y(d.order)+y.bandwidth()/2+4)
          .attr('text-anchor','middle').style('font-size','11px').text(d=>fmt(d.final_r_squared_mean));
      }}
      g.append('g').attr('class','axis').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).tickSizeOuter(0));
      g.append('g').attr('class','axis').call(d3.axisLeft(y).tickSizeOuter(0));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+34).attr('text-anchor','middle').text('temporal pole r');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-36).attr('text-anchor','middle').text('order q');
    }}
    function drawHeat() {{ root.querySelectorAll('[data-heat-grid] .fh-facet').forEach(drawHeatFacet); }}

    const curveGrid = d3.select(root.querySelector('[data-curve-grid]'));
    DATA.conditions.forEach(condition => {{
      const run = DATA.runs[condition];
      const facet = curveGrid.append('div').attr('class','fh-facet').attr('data-condition',condition);
      facet.append('div').attr('class','fh-facet-title')
        .text(`${{DATA.labels[condition]}} · ${{run.n_success}} stable`);
      facet.append('svg').attr('aria-label',`${{DATA.labels[condition]}} acquisition curves`);
    }});

    function interpolate(series,xValue) {{
      if (!series.length) return null;
      const idx=d3.bisector(d=>d.step).center(series,xValue);
      const a=series[Math.max(0,Math.min(series.length-1,idx))];
      const b=series[a.step <= xValue ? Math.min(series.length-1,idx+1) : Math.max(0,idx-1)];
      if (!b || a.step===b.step) return a.r_squared_mean;
      const t=(xValue-a.step)/(b.step-a.step);
      return a.r_squared_mean+t*(b.r_squared_mean-a.r_squared_mean);
    }}
    function drawCurveFacet(node) {{
      const condition=node.dataset.condition;
      const all=DATA.curves.filter(d=>d.condition===condition);
      const width=Math.max(300,node.clientWidth), height=270;
      const margin={{top:7,right:14,bottom:42,left:58}};
      const innerW=width-margin.left-margin.right, innerH=height-margin.top-margin.bottom;
      const svg=d3.select(node).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`);
      svg.selectAll('*').remove();
      const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
      const x=d3.scaleLinear().domain(d3.extent(all,d=>d.step)).nice().range([0,innerW]);
      const y=d3.scaleLinear().domain([-.08,1.02]).range([innerH,0]);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      g.append('line').attr('x1',0).attr('x2',innerW).attr('y1',y(.75)).attr('y2',y(.75)).attr('stroke',token('--border')).attr('stroke-dasharray','4 4');
      [1,2,3,4].forEach(q=>{{
        const series=all.filter(d=>d.order===q).sort((a,b)=>a.step-b.step);
        if (!enabled.has(q)) return;
        const area=d3.area().x(d=>x(d.step)).y0(d=>y(Math.max(-.08,d.r_squared_mean-d.r_squared_sem))).y1(d=>y(Math.min(1.02,d.r_squared_mean+d.r_squared_sem)));
        g.append('path').datum(series).attr('fill',orderColors[q-1]).attr('opacity',.14).attr('d',area);
        g.append('path').datum(series).attr('fill','none').attr('stroke',orderColors[q-1]).attr('stroke-width',2).attr('d',d3.line().x(d=>x(d.step)).y(d=>y(d.r_squared_mean)));
      }});
      g.append('g').attr('class','axis').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).ticks(width<380?4:6).tickFormat(d3.format('~s')));
      g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(5));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+37).attr('text-anchor','middle').text('optimizer step');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-43).attr('text-anchor','middle').text('validation R²');
      const hover=g.append('g').style('display','none');
      const guide=hover.append('line').attr('data-chart-hover-guide','').attr('y1',0).attr('y2',innerH).attr('stroke',token('--foreground')).attr('opacity',.35);
      const markers=new Map();
      [1,2,3,4].forEach(q=>markers.set(q,hover.append('circle').attr('data-chart-hover-marker','').attr('r',3.5).attr('fill',orderColors[q-1])));
      g.append('rect').attr('data-chart-hit','').attr('data-chart-hover-overlay','cross-series').attr('width',innerW).attr('height',innerH).attr('fill','transparent')
        .on('pointermove',(event)=>{{
          const [px]=d3.pointer(event); const step=x.invert(px); guide.attr('x1',px).attr('x2',px); hover.style('display',null);
          const rows=[];
          [1,2,3,4].forEach(q=>{{
            const series=all.filter(d=>d.order===q).sort((a,b)=>a.step-b.step);
            const value=enabled.has(q)?interpolate(series,step):null;
            markers.get(q).style('display',value===null?'none':null).attr('cx',px).attr('cy',value===null?0:y(value));
            if(value!==null) rows.push(`<span style="color:${{orderColors[q-1]}}">q=${{q}}</span>: ${{value.toFixed(3)}}`);
          }});
          showTip(event,`step ≈ ${{stepsFmt(Math.round(step))}}<br>${{rows.join('<br>')}}`);
        }}).on('pointerleave',()=>{{hover.style('display','none');hideTip();}});
    }}
    function drawCurves() {{ root.querySelectorAll('[data-curve-grid] .fh-facet').forEach(drawCurveFacet); }}

    const gainGrid=d3.select(root.querySelector('[data-gain-grid]'));
    ['rate','voltage'].forEach(dynamics=>{{
      const facet=gainGrid.append('div').attr('class','fh-facet').attr('data-dynamics',dynamics);
      facet.append('div').attr('class','fh-facet-title').text(`Tanh · ${{dynamics}} updates`);
      facet.append('svg').attr('aria-label',`Tanh ${{dynamics}} recurrent gain by order`);
    }});
    function drawGainFacet(node) {{
      const dynamics=node.dataset.dynamics, all=DATA.gain.filter(d=>d.dynamics===dynamics);
      const width=Math.max(300,node.clientWidth),height=260,margin={{top:7,right:14,bottom:42,left:58}};
      const innerW=width-margin.left-margin.right,innerH=height-margin.top-margin.bottom;
      const svg=d3.select(node).select('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`);svg.selectAll('*').remove();
      const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
      const x=d3.scaleLinear().domain([.17,1.13]).range([0,innerW]),y=d3.scaleLinear().domain([0,1.02]).range([innerH,0]);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH);
      [1,2,3,4].forEach(q=>{{
        if(!enabled.has(q)) return; const series=all.filter(d=>d.order===q).sort((a,b)=>a.gain-b.gain);
        g.append('path').datum(series).attr('fill','none').attr('stroke',orderColors[q-1]).attr('stroke-width',2).attr('d',d3.line().x(d=>x(d.gain)).y(d=>y(d.mean)));
        const pts=g.selectAll(`circle.gain-q${{q}}`).data(series).join('circle').attr('class',`gain-q${{q}}`).attr('cx',d=>x(d.gain)).attr('cy',d=>y(d.mean)).attr('r',4).attr('fill',orderColors[q-1]);
        pts.on('pointermove',(event,d)=>showTip(event,`q=${{q}}, g=${{d.gain}}<br>R²=${{d.mean.toFixed(3)}} ± ${{d.sem.toFixed(3)}}`)).on('pointerleave',hideTip);
      }});
      g.append('g').attr('class','axis').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).tickValues([.2,.85,1.1]));
      g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(5));
      g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+37).attr('text-anchor','middle').text('initial recurrent gain g');
      g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-43).attr('text-anchor','middle').text('final validation R²');
    }}
    function drawGain() {{root.querySelectorAll('[data-gain-grid] .fh-facet').forEach(drawGainFacet);}}

    function drawAll() {{ drawHeat(); drawCurves(); drawGain(); }}
    drawAll();
    const observer=new ResizeObserver(()=>drawAll()); observer.observe(root);
  }})();
  </script>
</div>
'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(fragment)
    print(f"wrote {args.output} ({len(fragment.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
