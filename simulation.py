import numpy as np
from particle import Particle
from forces import compute_density, compute_pressure, compute_accelerations
from exit_layout import generate_layout


class CrowdSimulation:
    def __init__(self, width=20.0, height=20.0, number_of_particles=100,
                 exit_width=1.8, random_seed=42, radius=0.22,
                 layout_seed=None, exits=None, separation_fraction=0.5):
        if width <= 4 * radius or height <= 4 * radius:
            raise ValueError('Room dimensions too small.')
        self.width, self.height = float(width), float(height)
        self.radius = float(radius)
        self.exit_width = float(exit_width)
        self.number_of_particles = int(number_of_particles)
        self.random_seed = int(random_seed)  # Keep crowd positions fixed between layouts
        self.layout_seed = int(random_seed if layout_seed is None else layout_seed)
        self.separation_fraction = float(separation_fraction)
        self._provided_exits = [dict(e) for e in exits] if exits is not None else None
        self.rng = np.random.default_rng(self.random_seed)

        self.h = 1.25
        self.free_speed = 1.3
        self.critical_density = 1.35
        self.jam_density = 3.7
        self.tau = 0.5
        self.pressure_coefficient = 4.0
        self.max_speed = 2.0
        self.elapsed_time = 0.0
        self.evacuation_time = None
        self.statistics_printed = False
        self.particles, self.finished_particles = [], []
        self.stuck_events = 0
        self.recovered_events = 0
        self.stuck_threshold = 2.0
        self.recovery_duration = 1.5
        self.queue_enabled = True
        self.queue_trigger_seconds = 1.5
        self.queue_release_seconds = 3.0
        self.queue_min_active_seconds = 3.0
        self.queue_activations = 0
        self._initial_people = None  # None: random mode; list: CSV mode
        self._configure_exits()
        self.create_random_particles(self.number_of_particles)
        self._initialize_queue_states()

    def _configure_exits(self):
        if self._provided_exits is None:
            self.exits = generate_layout(
                width=self.width, height=self.height,
                door_width=self.exit_width, seed=self.layout_seed,
                separation_fraction=self.separation_fraction)
        else:
            if len(self._provided_exits) != 4:
                raise ValueError('Exactly four exits required.')
            self.exits = [dict(e) for e in self._provided_exits]
        for e in self.exits:
            e['count'] = 0

    def _initialize_queue_states(self):
        self.queue_states = [dict(active=False, congested_for=0.0,
                                  clear_for=0.0, active_for=0.0,
                                  nearby=0, stuck=0, mean_speed=0.0)
                             for _ in self.exits]

    def create_random_particles(self, count):
        """Compact center cluster, identical across exit layouts for same seed."""
        spacing = 2 * self.radius + 0.055
        columns = int(np.ceil(np.sqrt(count)))
        rows = int(np.ceil(count / columns))
        if ((columns - 1) * spacing + 2*self.radius >= self.width or
                (rows - 1) * spacing + 2*self.radius >= self.height):
            raise ValueError('Crowd cluster does not fit inside the room.')
        x0 = (self.width - (columns - 1) * spacing) / 2
        y0 = (self.height - (rows - 1) * spacing) / 2
        positions = [(x0 + c * spacing, y0 + r * spacing)
                     for r in range(rows) for c in range(columns)][:count]
        self.rng.shuffle(positions)
        self.particles = []
        for i, position in enumerate(positions):
            jitter = self.rng.uniform(-0.012, 0.012, size=2)
            p = Particle(np.array(position) + jitter, mass=1.0)
            p.pedestrian_id = i
            p.exit_index = 0
            p.best_progress = float('inf')
            p.last_progress_time = 0.0
            p.stuck = False
            p.stuck_since = None
            p.recovery_until = 0.0
            p.yield_until = 0.0
            self.particles.append(p)

    def initialize_from_data(self, people):
        """Initialize the existing SPH model from observed pedestrian states.

        people: list of {id, position: [x,y], velocity: [vx,vy]}.
        The coordinates must already be in metres and fit inside this room.
        """
        if not people:
            raise ValueError("CSV data is empty")

        # Validate everything before changing the live simulation.
        prepared = []
        ids = set()
        for person in people:
            person_id = str(person["id"])
            if person_id in ids:
                raise ValueError(f"Duplicate pedestrian ID: {person_id}")
            ids.add(person_id)
            position = np.asarray(person["position"], dtype=float)
            velocity = np.asarray(person["velocity"], dtype=float)
            if position.shape != (2,) or velocity.shape != (2,):
                raise ValueError(f"ID {person_id}: position and velocity must be length 2")
            if not np.isfinite(position).all() or not np.isfinite(velocity).all():
                raise ValueError(f"ID {person_id}: non-finite coordinates")
            if not (self.radius <= position[0] <= self.width - self.radius
                    and self.radius <= position[1] <= self.height - self.radius):
                raise ValueError(f"ID {person_id}: position outside room")
            prepared.append({"id": person_id,
                             "position": position.copy(),
                             "velocity": velocity.copy()})

        for i, a in enumerate(prepared):
            for b in prepared[i + 1:]:
                if np.linalg.norm(a["position"] - b["position"]) < 2 * self.radius - 1e-8:
                    raise ValueError(f"Overlapping input particles: {a['id']} and {b['id']}")

        self._initial_people = prepared
        self.number_of_particles = len(prepared)
        self.elapsed_time = 0.0
        self.evacuation_time = None
        self.statistics_printed = False
        self.stuck_events = 0
        self.recovered_events = 0
        self.queue_activations = 0
        self.finished_particles = []
        self._configure_exits()
        self._initialize_queue_states()
        self.particles = []

        for index, person in enumerate(prepared):
            p = Particle(person["position"].copy(),
                         velocity=person["velocity"].copy(), mass=1.0)
            p.pedestrian_id = index    # Internal contiguous index for queue solver
            p.source_id = person["id"]  # Original ID used for outputs
            p.exit_index, _ = self.choose_exit(p)
            p.best_progress, _ = self._local_coords(p.position, p.exit_index)
            p.last_progress_time = 0.0
            p.stuck = False
            p.stuck_since = None
            p.recovery_until = 0.0
            p.yield_until = 0.0
            self.particles.append(p)

    def reset(self, number_of_particles=None, new_layout=False):
        # In CSV mode, preserve the observed starting state on Restart.
        if self._initial_people is not None:
            if number_of_particles is not None and int(number_of_particles) != len(self._initial_people):
                raise ValueError("Cannot change particle count in CSV mode")
            if new_layout and self._provided_exits is None:
                self.layout_seed += 1
            self.rng = np.random.default_rng(self.random_seed)
            self.initialize_from_data(self._initial_people)
            return

        if number_of_particles is not None:
            self.number_of_particles = int(number_of_particles)
        if new_layout and self._provided_exits is None:
            self.layout_seed += 1
        self.rng = np.random.default_rng(self.random_seed)
        self.elapsed_time = 0.0
        self.evacuation_time = None
        self.statistics_printed = False
        self.stuck_events = 0
        self.recovered_events = 0
        self.queue_activations = 0
        self.finished_particles = []
        self._configure_exits()
        self.create_random_particles(self.number_of_particles)
        self._initialize_queue_states()

    def _frame(self, e):
        """Inward origin at doorway center, outward unit normal and tangent."""
        mid = (e['start'] + e['end']) / 2
        if e['side'] == 'right':
            return np.array([self.width, mid]), np.array([1., 0.]), np.array([0., 1.])
        if e['side'] == 'left':
            return np.array([0., mid]), np.array([-1., 0.]), np.array([0., 1.])
        if e['side'] == 'top':
            return np.array([mid, self.height]), np.array([0., 1.]), np.array([1., 0.])
        if e['side'] == 'bottom':
            return np.array([mid, 0.]), np.array([0., -1.]), np.array([1., 0.])
        raise ValueError(f"Invalid wall: {e['side']}")

    def _local_coords(self, position, exit_index):
        """d = inside distance to wall; lateral = offset from door center."""
        origin, normal, tangent = self._frame(self.exits[exit_index])
        delta = np.asarray(position) - origin
        return -float(np.dot(delta, normal)), float(np.dot(delta, tangent))

    def get_exit_center(self, exit_info):
        origin, normal, _ = self._frame(exit_info)
        return origin + normal * (self.radius + 0.65)

    def choose_exit(self, particle):
        # Nearest path to doorway center, all four sides supported.
        distances = [np.linalg.norm(self.get_exit_center(e) - particle.position)
                     for e in self.exits]
        idx = int(np.argmin(distances))
        return idx, self.get_exit_center(self.exits[idx])

    def _wall_segments(self, side):
        L = self.height if side in ('left', 'right') else self.width
        openings = sorted((e for e in self.exits if e['side'] == side),
                          key=lambda e: e['start'])
        start = 0.0
        for e in openings:
            if e['start'] > start:
                yield start, e['start']
            start = max(start, e['end'])
        if start < L:
            yield start, L

    def _wall_constraints(self, p):
        """Resolve circle vs solid wall segments incl. doorframe corners."""
        pos, vel, r = p.position, p.velocity, self.radius
        for side in ('left', 'right', 'bottom', 'top'):
            for start, end in self._wall_segments(side):
                if side == 'left':
                    closest = np.array([0., np.clip(pos[1], start, end)])
                    fallback = np.array([1., 0.])
                elif side == 'right':
                    closest = np.array([self.width, np.clip(pos[1], start, end)])
                    fallback = np.array([-1., 0.])
                elif side == 'bottom':
                    closest = np.array([np.clip(pos[0], start, end), 0.])
                    fallback = np.array([0., 1.])
                else:
                    closest = np.array([np.clip(pos[0], start, end), self.height])
                    fallback = np.array([0., -1.])
                delta = pos - closest
                distance = np.linalg.norm(delta)
                if distance < r:
                    normal = delta / distance if distance > 1e-12 else fallback
                    # If penetration is ambiguous, choose the inward normal.
                    if ((side == 'left' and pos[0] < 0) or
                        (side == 'right' and pos[0] > self.width) or
                        (side == 'bottom' and pos[1] < 0) or
                        (side == 'top' and pos[1] > self.height)):
                        normal = fallback
                    pos[:] = closest + normal * r
                    vn = float(np.dot(vel, normal))
                    if vn < 0:
                        vel[:] -= vn * normal

    def _local_avoidance(self, p):
        """Approach door and avoid blockers, expressed in each door's axes."""
        e = self.exits[p.exit_index]
        _, outward, tangent = self._frame(e)
        d, lateral = self._local_coords(p.position, p.exit_index)
        steering = np.zeros(2)
        if d < 3.0:
            steering += tangent * np.clip(-lateral * 3.0, -2.5, 2.5) * np.clip((3-d)/3,0,1)
        for other in self.particles:
            if other is p:
                continue
            rel = other.position - p.position
            forward = float(np.dot(rel, outward))
            sideways = float(np.dot(rel, tangent))
            if not (0 < forward < 0.95 and abs(sideways) < 0.60):
                continue
            weight = (0.95-forward)/0.95 * (0.60-abs(sideways))/0.60
            side = -np.sign(sideways) if abs(sideways) > .035 else -np.sign(lateral)
            if side == 0:
                side = 1.0 if p.pedestrian_id % 2 else -1.0
            steering += tangent * (1.2 * weight * side / max(np.linalg.norm(rel), .25))
        return np.clip(steering, -3.0, 3.0)

    def _update_stuck_states(self):
        for p in self.particles:
            d, _ = self._local_coords(p.position, p.exit_index)
            if d < p.best_progress - 0.20:
                p.best_progress = d
                p.last_progress_time = self.elapsed_time
                if p.stuck:
                    self.recovered_events += 1
                p.stuck = False
                p.stuck_since = None
            elif d > p.best_progress + 0.4:
                p.best_progress = d
                p.last_progress_time = self.elapsed_time
            near_exit = d < 2.5 and d >= -self.radius
            stalled = self.elapsed_time-p.last_progress_time >= self.stuck_threshold
            if near_exit and stalled and not p.stuck:
                p.stuck = True
                p.stuck_since = self.elapsed_time
                self.stuck_events += 1
            if not near_exit:
                p.stuck = False
                p.stuck_since = None
                p.last_progress_time = self.elapsed_time
                p.best_progress = d

    def _recovery_steering(self, p):
        if not p.stuck:
            return np.zeros(2)
        _, outward, tangent = self._frame(self.exits[p.exit_index])
        _, lateral = self._local_coords(p.position, p.exit_index)
        ahead = []
        for other in self.particles:
            if other is p:
                continue
            rel = other.position-p.position
            f = float(np.dot(rel, outward))
            s = float(np.dot(rel, tangent))
            if -0.12 < f < .85 and abs(s) < .55:
                ahead.append(other)
        if not ahead:
            return outward + tangent * np.clip(-2*lateral, -2, 2)
        contenders = ahead + [p]
        leader = min(contenders,
                     key=lambda q: (-round(float(np.dot(q.position, outward)), 2),
                                    q.pedestrian_id))
        if leader is p:
            return 1.5*outward + tangent*np.clip(-2.5*lateral,-2,2)
        side = -np.sign(lateral)
        if side == 0:
            side = 1 if p.pedestrian_id % 2 else -1
        return -1.8*outward + 2.0*side*tangent

    def _update_queue_states(self, dt):
        for idx, state in enumerate(self.queue_states):
            nearby = [p for p in self.particles if p.exit_index == idx
                      and -self.radius <= self._local_coords(p.position,idx)[0] <= 2.0]
            stuck = sum(bool(p.stuck) for p in nearby)
            mean_speed = float(np.mean([np.linalg.norm(p.velocity) for p in nearby])) if nearby else 0.
            state.update(nearby=len(nearby), stuck=stuck, mean_speed=mean_speed)
            congested = len(nearby)>=3 and stuck>=3 and (mean_speed<.35 or stuck>=5)
            if congested:
                state['congested_for']+=dt
                state['clear_for']=0.
            else:
                state['clear_for']+=dt
                state['congested_for']=0.
            if state['active']:
                state['active_for']+=dt
                if (state['active_for']>=self.queue_min_active_seconds and
                        state['clear_for']>=self.queue_release_seconds):
                    state['active']=False
                    state['active_for']=0.
            elif self.queue_enabled and state['congested_for']>=self.queue_trigger_seconds:
                state['active']=True
                state['active_for']=0.
                state['clear_for']=0.
                self.queue_activations+=1
                print(f'[{self.elapsed_time:.1f}s] Exit {idx+1}: QUEUE ON')

    def _queue_steerings(self):
        commands = {p.pedestrian_id:np.zeros(2) for p in self.particles}
        for idx,state in enumerate(self.queue_states):
            if not state['active']:
                continue
            e = self.exits[idx]
            _, outward, tangent = self._frame(e)
            usable_width = e['end']-e['start'] - 2*self.radius
            lane_spacing = 2*self.radius+.08
            lane_count = max(1, 1+int(max(0,usable_width)//lane_spacing))
            lane_offsets=[(i-(lane_count-1)/2)*lane_spacing for i in range(lane_count)]
            nearby = [p for p in self.particles if p.exit_index==idx
                      and -self.radius<self._local_coords(p.position,idx)[0]<3.]
            groups=[[] for _ in lane_offsets]
            for p in nearby:
                _,sideways=self._local_coords(p.position,idx)
                k=int(np.argmin([abs(sideways-l) for l in lane_offsets]))
                groups[k].append(p)
            for lane_idx,people in enumerate(groups):
                people.sort(key=lambda p:(self._local_coords(p.position,idx)[0],p.pedestrian_id))
                leader=None
                for p in people:
                    d, sideways=self._local_coords(p.position,idx)
                    approach=np.clip((3-max(0,d))/3,0,1)
                    lateral=np.clip(3*(lane_offsets[lane_idx]-sideways),-2,2)
                    forward=.4
                    if leader is not None:
                        lead_d,_=self._local_coords(leader.position,idx)
                        gap=d-lead_d
                        safe_gap=2*self.radius+.12
                        if gap < safe_gap+.30:
                            forward=-3.5*np.clip((safe_gap+.30-gap)/.30,0,1)
                    commands[p.pedestrian_id]+=approach*(forward*outward+lateral*tangent)
                    leader=p
        return commands

    def queue_diagnostics(self):
        return {'queue_active':any(s['active'] for s in self.queue_states),
                'active_exits':[i+1 for i,s in enumerate(self.queue_states) if s['active']],
                'queue_activations':self.queue_activations,
                'per_exit':[dict(s) for s in self.queue_states]}

    def collision_diagnostics(self):
        overlap=0.
        for i,a in enumerate(self.particles):
            for b in self.particles[i+1:]:
                overlap=max(overlap,2*self.radius-np.linalg.norm(a.position-b.position))
        return {'max_overlap_m':max(0.,float(overlap)),
                'stuck_now':sum(p.stuck for p in self.particles),
                'stuck_events':self.stuck_events,
                'recovered_events':self.recovered_events,
                'queue_active':any(s['active'] for s in self.queue_states),
                'queue_activations':self.queue_activations}

    def _resolve_collisions(self):
        diameter=2*self.radius
        people=self.particles
        for _ in range(6):
            for i in range(len(people)):
                for j in range(i+1,len(people)):
                    a,b=people[i],people[j]
                    delta=b.position-a.position
                    d=np.linalg.norm(delta)
                    if d>=diameter:
                        continue
                    direction=delta/d if d>1e-12 else np.array([1.,0.])
                    shift=.5*(diameter-d)*direction
                    a.position-=shift
                    b.position+=shift
            for p in people:
                self._wall_constraints(p)

    def _crossed_exit(self, position):
        """Identify an exit after center has fully cleared a doorway."""
        for idx,e in enumerate(self.exits):
            d, lateral=self._local_coords(position,idx)
            half=(e['end']-e['start'])/2
            if d < -self.radius and abs(lateral) <= half-self.radius:
                return idx
        return None

    def step(self, dt):
        if dt <= 0:
            raise ValueError('dt must be positive')
        if not self.particles:
            return
        compute_density(self.particles,self.h)
        compute_pressure(self.particles,self.critical_density,self.pressure_coefficient)
        targets=[]
        for p in self.particles:
            idx,target=self.choose_exit(p)
            if idx!=p.exit_index:
                p.best_progress=float('inf')
                p.last_progress_time=self.elapsed_time
                p.stuck=False
            p.exit_index=idx
            targets.append(target)
        compute_accelerations(self.particles,self.h,targets,self.free_speed,
                              self.critical_density,self.jam_density,self.tau)
        old_positions=[p.position.copy() for p in self.particles]
        self._update_stuck_states()
        self._update_queue_states(dt)
        queue_commands=self._queue_steerings()
        extras=[]
        for p in self.particles:
            if self.queue_states[p.exit_index]['active']:
                extras.append(queue_commands[p.pedestrian_id])
            else:
                extras.append(self._local_avoidance(p)+self._recovery_steering(p))
        for p,extra in zip(self.particles,extras):
            p.acceleration+=extra
            p.velocity+=p.acceleration*dt
            speed=np.linalg.norm(p.velocity)
            if speed>self.max_speed:
                p.velocity*=self.max_speed/speed
            p.position+=p.velocity*dt
            self._wall_constraints(p)
        self._resolve_collisions()
        for p,old in zip(self.particles,old_positions):
            p.velocity=(p.position-old)/dt
            speed=np.linalg.norm(p.velocity)
            if speed>self.max_speed:
                p.velocity*=self.max_speed/speed
        for p in self.particles[:]:
            idx=self._crossed_exit(p.position)
            if idx is not None:
                self.particles.remove(p)
                self.finished_particles.append(p)
                self.exits[idx]['count']+=1
        self.elapsed_time+=dt
        if not self.particles and self.evacuation_time is None:
            self.evacuation_time=self.elapsed_time
            if not self.statistics_printed:
                self.print_statistics()
                self.statistics_printed=True

    def print_statistics(self):
        print(f'Finished: {len(self.finished_particles)}/{self.number_of_particles}; '
              f'Time: {self.elapsed_time:.2f}s; '
              f'Exit counts: {[e["count"] for e in self.exits]}; '
              f'Stuck events: {self.stuck_events}; '
              f'Recoveries: {self.recovered_events}; '
              f'Queue activations: {self.queue_activations}')
