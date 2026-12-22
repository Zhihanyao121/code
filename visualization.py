"""Interactive room viewer: fixed blue exit, three random green exits.

Run: python visualization.py --people 100 --seed 42
The Next Layout button changes doors but preserves initial crowd seed.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from matplotlib.colors import Normalize


def draw_room(ax, sim):
    ax.clear()
    for side in ('left', 'right', 'bottom', 'top'):
        openings = sorted(enumerate(sim.exits), key=lambda x: x[1]['start'])
        openings = [(i,e) for i,e in openings if e['side']==side]
        length = sim.height if side in ('left','right') else sim.width
        prev=0.
        def segment(a,b,color,lw):
            if b<=a: return
            if side=='left': xs,ys=[0,0],[a,b]
            elif side=='right': xs,ys=[sim.width]*2,[a,b]
            elif side=='bottom': xs,ys=[a,b],[0,0]
            else: xs,ys=[a,b],[sim.height]*2
            ax.plot(xs,ys,color=color,linewidth=lw,solid_capstyle='butt')
        for idx,e in openings:
            segment(prev,e['start'],'black',2)
            is_normal=e.get('kind')=='normal'
            segment(e['start'],e['end'],'royalblue' if is_normal else 'forestgreen',6)
            mid=(e['start']+e['end'])/2
            if side=='left': x,y=-0.5,mid
            elif side=='right': x,y=sim.width+0.5,mid
            elif side=='bottom': x,y=mid,-0.5
            else: x,y=mid,sim.height+0.5
            ax.text(x,y,str(idx+1),ha='center',va='center',fontsize=9)
            prev=e['end']
        segment(prev,length,'black',2)
    ax.set_xlim(-1.1,sim.width+1.1)
    ax.set_ylim(-1.1,sim.height+1.1)
    ax.set_aspect('equal')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')


def run_single_viewer(simulation, experiment_mode=False,
                      number_of_particles=None, random_seed=None, exit_widths=None):
    """Compatible entry point with older visualization.py callers."""
    sim=simulation
    state={'simulation':sim,'running':True,'speed':1}
    fig,ax=plt.subplots(figsize=(11,8))
    fig.subplots_adjust(left=.08,right=.94,top=.85,bottom=.26)
    color_norm=Normalize(vmin=0,vmax=sim.jam_density)
    plot={'scatter':None}
    info=fig.text(.5,.21,'',ha='center',va='center',fontsize=10)
    status=fig.text(.5,.177,'',ha='center',va='center',fontsize=10)
    details=fig.text(.5,.14,'',ha='center',va='center',fontsize=9)

    def redraw_scene():
        current=state['simulation']
        draw_room(ax,current)
        ax.set_title(f'One Fixed + Three Random Emergency Exits | Layout Seed {current.layout_seed}')
        fig.suptitle('SPH-CFD Crowd Evacuation — Exit Placement Study',fontsize=14)
        plot['scatter']=ax.scatter([],[],s=40,c=[],cmap='viridis',norm=color_norm)
        fig.canvas.draw_idle()

    def refresh_particles():
        current=state['simulation']
        if current.particles:
            positions=np.asarray([p.position for p in current.particles])
            densities=np.asarray([p.density for p in current.particles])
        else:
            positions=np.empty((0,2)); densities=np.array([])
        plot['scatter'].set_offsets(positions)
        plot['scatter'].set_array(densities)

    def refresh_status():
        current=state['simulation']
        q=current.queue_diagnostics()
        counts=[e['count'] for e in current.exits]
        info.set_text(
            f'Remaining: {len(current.particles)} | Evacuated: {len(current.finished_particles)}'
            f' | Time: {current.elapsed_time:.2f}s | Counts E1-E4: {counts}')
        status.set_text(
            f'Stuck: {sum(bool(p.stuck) for p in current.particles)} | '
            f'Queue: {"ACTIVE" if q["queue_active"] else "NORMAL"} | '
            f'Activations: {q["queue_activations"]}')
        status.set_color('#b45309' if q['queue_active'] else 'black')
        details.set_text('  |  '.join(
            f'E{i+1}: nearby={s["nearby"]} stuck={s["stuck"]} '
            f'{"QUEUE" if s["active"] else "normal"}'
            for i,s in enumerate(q['per_exit'])))

    redraw_scene()
    refresh_particles()
    refresh_status()
    specs=[(.12,'Pause'),(.32,'Speed: 1x'),(.52,'Restart'),(.72,'Next Layout')]
    buttons=[Button(fig.add_axes([x,.045,.16,.06]),label) for x,label in specs]
    pause_btn,speed_btn,restart_btn,next_btn=buttons

    def reset_controls():
        state['running']=True
        state['speed']=1
        pause_btn.label.set_text('Pause')
        speed_btn.label.set_text('Speed: 1x')

    def pause(_):
        state['running']=not state['running']
        pause_btn.label.set_text('Pause' if state['running'] else 'Resume')
        fig.canvas.draw_idle()

    def speed(_):
        state['speed']={1:2,2:4,4:1}[state['speed']]
        speed_btn.label.set_text(f'Speed: {state["speed"]}x')
        fig.canvas.draw_idle()

    def restart(_):
        state['simulation'].reset(new_layout=False)
        reset_controls()
        redraw_scene();refresh_particles();refresh_status()
        fig.canvas.draw_idle()

    def next_layout(_):
        state['simulation'].reset(new_layout=True)
        reset_controls()
        redraw_scene();refresh_particles();refresh_status()
        fig.canvas.draw_idle()

    for b,callback in zip(buttons,[pause,speed,restart,next_layout]):
        b.on_clicked(callback)

    def update(_):
        current=state['simulation']
        if state['running'] and current.particles:
            for _ in range(state['speed']):
                if current.particles:
                    current.step(.02)
        refresh_particles();refresh_status()
        return (plot['scatter'],)

    animation=FuncAnimation(fig,update,interval=50,blit=False,
                            cache_frame_data=False)
    fig._animation=animation
    fig._buttons=buttons
    plt.show()


def run_animation(simulation):
    run_single_viewer(simulation)


def run_experiment_comparison(number_of_particles=100,random_seed=42,
                              exit_widths=None):
    from simulation import CrowdSimulation
    run_animation(CrowdSimulation(number_of_particles=number_of_particles,
                                  random_seed=random_seed))


if __name__=='__main__':
    from simulation import CrowdSimulation
    parser=argparse.ArgumentParser()
    parser.add_argument('--people',type=int,default=100)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--width',type=float,default=20.)
    parser.add_argument('--height',type=float,default=20.)
    parser.add_argument('--experiment',action='store_true',help='Kept for old CLI compatibility')
    args=parser.parse_args()
    if args.people<1:parser.error('--people must be positive')
    run_animation(CrowdSimulation(width=args.width,height=args.height,
                                  number_of_particles=args.people,
                                  random_seed=args.seed))
