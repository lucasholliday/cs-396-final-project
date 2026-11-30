"""Film review based on an image of the shaft and a head reference at contact."""
import json
import math
from functools import lru_cache
from .catalog import ROOT

@lru_cache(maxsize=1)
def reviewed():
    path=ROOT/'annotations/coach_address_guides.json'
    return json.loads(path.read_text())['shots']

def face(frame):
    pts=[p for p in frame[:11] if p[3] is not None and p[3]>.65 and
         all(v is not None and 0<=v<=1 for v in p[:2])]
    if len(pts)<5:return None
    xs=[p[0]*540 for p in pts]; ys=[p[1]*960 for p in pts]
    radius=max(13,min(44,(max(xs)-min(xs))*.85))
    return [round((min(xs)+max(xs))/2),round((min(ys)+max(ys))/2-radius*.18),round(radius)]

def outline(frame, ids):
    pts=[frame[i] for i in ids]
    if any(p[3] is None or p[3]<.65 or any(x is None or not 0<=x<=1 for x in p[:2]) for p in pts):
        return None
    return [[round(p[0]*540),round(p[1]*960)] for p in pts]

def geometry(r,frames):
    entry=reviewed().get(r['id'],{}) if not r.get('live') else {}
    if entry and (entry.get('source_sha256')!=r.get('sha256') or entry.get('start')!=r.get('start')):
        entry={}
    if entry.get('checkpoints'):
        frames[:]=entry['checkpoints']
    marks=entry.get('marks',{})
    guide=entry.get('guide')
    segments={}
    for j in (1,2,3,5):
        item=marks.get(str(j))
        if item and frames[j-1]<item['frame'] and (j==5 or item['frame']<frames[j+1]):
            frames[j]=item['frame'];segments[str(item['frame'])]=item['line']
    opening=r['landmarks'][0]
    if not guide and r.get('live'):
        lw,rw,rs,ra=opening[15],opening[16],opening[12],opening[28]
        if all(p[3] is not None and p[3]>.5 for p in (lw,rw,rs,ra)):
            grip=[round((lw[0]+rw[0])*270),round((lw[1]+rw[1])*480)]
            sh=[round(rs[0]*540),round(rs[1]*960)]
            bt=r.get('ball_track') or []
            if bt and bt[0].get('x') is not None:
                hosel=[round(bt[0]['x']*.5)-6,round(bt[0]['y']*.5)]
            else:
                hosel=[min(530,grip[0]+round((ra[1]*960-grip[1])*.55)),round(ra[1]*960)]
            guide=dict(grip=grip,hosel=hosel,toe=[hosel[0]+6,hosel[1]+2],shoulder=sh)
    if guide:segments['0']=[guide['grip'],guide['hosel']]
    delivery=r['landmarks'][frames[4]]
    elbow=entry.get('top_trail_elbow',{})
    fold=(elbow.get('path') if elbow.get('frame')==frames[2] and
          elbow.get('arm')=='anatomical_right' and elbow.get('status')=='visually_located' else None)
    body=dict(knee=outline(opening,[24,26,28]),arm=outline(opening,[12,14,16]),
              fold=fold,
              spine_start=outline(opening,[24,12]),spine_hit=outline(delivery,[24,12]))
    face_review=entry.get('impact_face_review',{})
    face_cue=(face_review.get('cue') if face_review.get('frame')==frames[4] and
              face_review.get('direction')=='down_toward_ball_area' else None)
    eye=outline(delivery,[5])
    return dict(body=body,guide=guide,eye_origin=eye[0] if eye else None,face_cue=face_cue,segments=segments,top_note=entry.get('top_note'),reviewed_delivery=bool(entry.get('impact_frame')),head_start=face(r['landmarks'][0]),
                head_impact=face(r['landmarks'][frames[4]]))

def plane_position(line,guide):
    if not line or not guide:return None
    # Compare the section of shaft in view against the two fixed address rays.
    def side(x,y):
        def at(a,b):
            return a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
        x1,x2=sorted([at(guide['hosel'],guide['grip']),at(guide['toe'],guide['shoulder'])])
        if x<x1-8:return 'left'
        if x>x2+8:return 'right'
        return 'inside'
    sides={side(*p) for p in line}
    if len(sides)==1:return next(iter(sides))
    if sides=={'left','inside'}:return 'shaft_edge'
    if sides=={'right','inside'}:return 'shoulder_edge'
    return 'cross'

DEMO='https://www.titleist.com/videos/instruction/'
LINKS={
    'take':('Train the first move','Jason Baile · takeaway drill','golf-swing-takeaway'),
    'mirror':('Rehearse the backswing in a mirror','Justin Parsons · mirror drill','indoor-training-backswing'),
    'torch':('Check the shaft at the top','Trillium Rose · flashlight drill','flashlight-drill-for-more-consistency'),
    'finish':('Swing through to a balanced finish','Jennifer Hudson · finish drill','how-to-finish-your-swing')
}
def finding(label, observation, meaning, kind, paths=None, anchor=None):
    return dict(overlay=label,feedback=observation,metric_callout=meaning,
                kind=kind,paths=paths or [],anchor=anchor)


def bend(points):
    a,b,c=points
    u=[a[i]-b[i] for i in (0,1)]
    v=[c[i]-b[i] for i in (0,1)]
    length=math.hypot(*u)*math.hypot(*v)
    if length<1:return None
    return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(u,v))/length))))


def make_lesson(p):
    geo=p['marks']
    body=geo['body']
    tools=[[] for _ in p['phases']]
    directions={'inside':'between your address lines','left':'outside the lower shaft line',
                'right':'outside the upper shoulder line','shaft_edge':'across the lower shaft line',
                'shoulder_edge':'across the upper shoulder line','cross':'across both address lines'}
    labels={'inside':'Between the guides','left':'Below the shaft guide','right':'Above the shoulder guide',
            'shaft_edge':'Crosses shaft line','shoulder_edge':'Crosses shoulder line','cross':'Crosses both guides'}
    zones={}
    for phase,key,label in [(0,'knee','Knee flex'),(0,'arm','Arm hang'),(2,'fold','Right trail elbow')]:
        pts=body[key]
        if not pts or bend(pts) is None:continue
        angle=bend(pts)
        if key=='knee':
            flex=angle<167
            obs='Your trail knee has a visible bend at address.' if flex else 'Your trail leg looks close to straight at address.'
            meaning='That flex gives you room to change direction from an athletic stance.' if flex else 'A straighter knee leaves less room to absorb the turn from this starting position.'
        elif key=='arm':
            hanging=abs(pts[-1][0]-pts[0][0])<.32*abs(pts[-1][1]-pts[0][1])
            obs='Your trail hand hangs almost directly beneath your shoulder.' if hanging else 'Your trail hand sits out in front of your shoulder at address.'
            meaning='The club is within reach without a pronounced reach toward the ball.' if hanging else 'The arm angles out toward the grip, giving your hands more space from your legs.'
        else:
            obs='Your right elbow folds as the club reaches the top. The mark follows the bend in the trail arm.'
            meaning='The short lines follow the upper arm and forearm on either side of the visible bend.'
        tools[phase].append(finding(label,obs,meaning,'body',[pts],pts[1]))
    for j,ph in enumerate(p['phases']):
        seg=geo['segments'].get(str(ph['frame']))
        if j==4:continue
        if not seg:
            if j==3 and geo['guide']:
                tools[j].append(finding('Late downswing','Your hands have dropped toward belt height and the club is approaching the ball.',
                    'The shaft is too blurred or foreshortened here for a reliable comparison with the address lines.','clear'))
            if not tools[j]:
                tools[j].append(finding('Shaft obscured','The shaft blends into the golfer or background here.',
                   'The image does not resolve its direction well enough to judge this position.','clear'))
            continue
        a,b=seg
        slope=math.degrees(math.atan2(abs(b[1]-a[1]),abs(b[0]-a[0])))
        shape='nearly upright' if slope>72 else 'nearly level' if slope<18 else 'diagonal'
        zone=plane_position(seg,geo['guide']) if j in (1,3) else None
        zones[j]=zone
        if j==0:
            label='Swing plane lines';obs='The lower blue line follows your shaft at setup, and the dashed top line runs through your trail shoulder—setting the path for your backswing and downswing.'
            meaning='Lower blue line = setup shaft angle; upper dashed line = ball-to-shoulder plane.'
        elif zone:
            label=labels[zone]
            obs=f"Your shaft is {shape} {'on the way back' if j==1 else 'on the return'}, with the marked section {directions[zone]}."
            meaning={'inside':'That is a good match to the corridor established by your setup.',
              'right':'The whole visible section is on the steep side of your setup corridor.',
              'left':'The whole visible section is on the shallow side of your setup corridor.',
              'shaft_edge':'Part of the shaft extends beyond the shallow edge. It has not moved wholly outside the corridor.',
              'shoulder_edge':'Part of the shaft extends beyond the steep edge. It has not moved wholly outside the corridor.',
              'cross':'The shaft cuts across the width of the corridor instead of running along it.'}[zone]
            if j==3:
                obs='Your hands have dropped toward belt height. The visible shaft runs '+directions[zone]+' as the club approaches the ball.'
            if j==3 and zones.get(1):
                prior=zones[1]
                if prior=='inside' and zone!='inside':meaning+=' It was between the lines going back, so the departure appears on the downswing.'
                elif prior!='inside' and zone=='inside':meaning+=' It was '+directions[prior]+' going back and has returned between the lines for delivery.'
                elif prior==zone:meaning+=' The backswing showed the same relationship.'
        elif j==5:
            label='Release through the finish'
            obs=('The club wraps across your shoulders, with the head end below the grip.' if b[1]>a[1]+13 else
                 'The clubhead is still raised above the grip in your finish.' if b[1]<a[1]-13 else
                 'The shaft finishes almost level across your shoulders.')
            meaning='The club has continued around you after the ball has gone. The finish records that release; it cannot establish how square the face was at contact.'
        else:
            label='Shaft at the top' if j==2 else 'Shaft direction'
            obs=f'The visible part of the shaft is {shape} at this checkpoint.'
            meaning='The club head and grip project close together when the shaft points into the camera view. Its screen angle alone cannot establish face direction.'
        tools[j].append(finding(label,obs,meaning,'plane' if j in (0,1,3) else 'shaft',[seg],b))
    start,hit=geo['head_start'],geo['head_impact']
    if hit and geo.get('face_cue'):
        cue=geo['face_cue']
        visual=('Your cap brim is tipped down toward the hitting area as the club arrives.'
                if cue=='cap brim' else 'Your face is still angled down toward the ball area as the club arrives.')
        tools[4].append(finding('Eye on the ball',visual,
            'There is no visible head turn up the range at this instant. The cone illustrates the likely viewing direction from head orientation. Exact eye gaze is unresolved.',
            'face_direction',anchor=geo.get('eye_origin') or hit[:2]))
    if start and hit:
        dx,dy=hit[0]-start[0],hit[1]-start[1]
        close=math.hypot(dx,dy)<start[2]*.55
        label='Head stays centered' if close else ('Head lowers' if dy>0 else 'Head rises') if abs(dy)>=abs(dx) else ('Head shifts right' if dx>0 else 'Head shifts left')
        obs='Your head remains close to its starting position as the club returns.' if close else 'Your head moves '+('lower' if dy>0 else 'higher' )+' relative to address.' if abs(dy)>=abs(dx) else 'Your head shifts toward screen '+('right' if dx>0 else 'left')+' as the club returns.'
        meaning='The overlapping rings show a steady head position through delivery.' if close else 'The solid ring marks delivery and the dashed ring marks address. This displacement is visible before the finish.'
        tools[4].append(finding(label,obs,meaning,'head',anchor=hit[:2]))
    pre,post=body['spine_start'],body['spine_hit']
    if pre and post:
        hip=post[0];shift=hip[0]-pre[0][0]
        threshold=max(9,abs(pre[0][1]-pre[1][1])*.10)
        direction='toward the ball' if shift>0 else 'away from the ball'
        if geo['guide'] and geo['guide']['toe'][0]<pre[0][0]:direction='away from the ball' if shift>0 else 'toward the ball'
        moved=abs(shift)>threshold
        tools[4].append(finding('Hip depth','Your trail hip moves '+direction+' relative to its address line.' if moved else 'Your trail hip stays near its address depth at delivery.',
            ('That brings the hip closer to the space the club travels through.' if direction=='toward the ball' else 'That leaves more space between the hip and the ball in this view.') if moved else 'You preserve space between the hip and the ball as the club comes through.',
            'hip',[[[pre[0][0],pre[0][1]-38],[pre[0][0],pre[0][1]+38]],[pre[0],hip]],hip))
        def lean(points):
            hip,shoulder=points
            return math.degrees(math.atan2(abs(shoulder[0]-hip[0]),max(1,hip[1]-shoulder[1])))
        delta=lean(post)-lean(pre)
        label='Forward tilt maintained' if abs(delta)<8 else 'More upright at delivery' if delta<0 else 'More forward tilt'
        obs='Your shoulder-to-hip line keeps much the same forward tilt through delivery.' if abs(delta)<8 else 'Your upper body appears more upright than at address.' if delta<0 else 'Your upper body tips farther forward than at address.'
        tools[4].append(finding(label,obs,'The solid shoulder-to-hip line shows delivery and the dashed line shows your starting posture. Rotation can also change how this angle looks from behind.','posture',[pre,post],post[1]))
    if not tools[4]:tools[4].append(finding('Delivery','The body landmarks are obscured at delivery.','Head and posture comparisons are unavailable in this frame.','clear'))
    cards=[dict(**items[0],headline=items[0]['overlay'],tools=items) for items in tools]
    back,down=zones.get(1),zones.get(3)
    primary=3 if down else 1 if back else 4
    primary_tool=0
    if back and down:
        route=(f"The shaft stays {directions[down]} at both checkpoints." if back==down else
               f"Going back, the shaft is {directions[back]}. At belt height on the return, it is {directions[down]}.")
    else:
        route=cards[primary]['feedback']
    if down in ('shoulder_edge','right'):
        title='Test a flatter return'
        cue='From the top, rehearse dropping the shaft slightly flatter. Hit one half shot and compare the shoulder-side crossing.'
    elif down in ('shaft_edge','left'):
        title='Bring the return closer to the shaft line'
        cue='Make a waist-high rehearsal with the club a little more in front of you. Compare the return with the lower guide.'
    elif down=='cross':
        title='Narrow the crossing'
        cue='Stop at belt height during a slow downswing. Rehearse lining up the shaft along the corridor, then film a half shot.'
    elif down=='inside' and back!='inside' and back:
        title='Preserve the return'
        cue=f'The backswing was {directions[back]}, but the return came between the lines. Reproduce that delivery on three half shots before changing the takeaway.'
    elif down=='inside':
        title='Repeat the delivery'
        cue='Your return already fits the address corridor. Hit a half shot and a full shot to see whether the same return holds at both speeds.'
    elif back:
        route+=' The late delivery frame does not resolve the shaft.'
        title='Check the takeaway'
        cue=f'Rehearse the takeaway that placed the shaft {directions[back]}. Film the return in brighter light before making a downswing change.'
    else:
        title='Establish a visible reference'
        cue='Film a slow half swing with the shaft silhouetted against a plain background.'
    secondary=5
    secondary_tool=0
    secondary_note=cards[5]['feedback']
    follow='Hold the finish for three counts and compare where the shaft settles after the release.'
    if start and hit and pre and post:
        hip_note=next(x for x in tools[4] if x['kind']=='hip')
        head_note=next(x for x in tools[4] if x['kind']=='head')
        hip_change=moved and abs(shift)>threshold*2 and abs(delta)>=8
        head_change=math.hypot(dx,dy)>start[2]*1.25
        if hip_change or head_change:
            secondary=4
            topic=hip_note if hip_change else head_note
            secondary_tool=tools[4].index(topic)
            secondary_note=topic['feedback']
            if hip_change:
                follow=f'Make two slow deliveries beside an imaginary line behind your hips. Compare the hip moving {direction} with this frame on the next filmed shot.'
            else:
                follow='Film two half swings with the camera fixed. Compare how far the two head rings separate at contact and whether the strike repeats.'
    # When the shaft stays inside both ways, emphasize a visible change at impact.
    if secondary==4 and (not down or back==down=='inside'):
        primary,secondary=secondary,primary
        primary_tool,secondary_tool=secondary_tool,primary_tool
        route,secondary_note=secondary_note,route
        cue,follow=follow,cue
        title=tools[primary][primary_tool]['overlay']
    links=['mirror'] if secondary==4 or primary==4 else ['mirror','finish']
    drills=[
        dict(title=title,body=cue,check=route,phase=primary,tool=primary_tool),
        dict(title=tools[secondary][secondary_tool]['overlay'],body=follow,check=secondary_note,phase=secondary,tool=secondary_tool),
        dict(title='Test it with three balls',body='Keep the target and camera fixed. Compare the same checkpoint on your best and least solid strike.',check='Keep a change only when contact or start direction also improves.',phase=primary,tool=primary_tool)]
    return dict(phases=cards,shot_shape_summary='Down-the-line film review',strengths=[cards[primary]['feedback']],
                highlight=dict(phase=primary,tool=primary_tool),top_focus=route,related=secondary_note,drills=[d['body'] for d in drills],practice=drills,
                links=[dict(title=LINKS[k][0],detail=LINKS[k][1],url=DEMO+LINKS[k][2]) for k in links])

def playback_segments(r):
    """Short-lived video-only candidates for playback, separate from the reviewed notes."""
    path=ROOT/'data/processed/ai_coach/club'/f"{r['id']}.json"
    rays=(r.get('poseformer_v2') or {}).get('shaft_ray_deg') or []
    if not rays or not path.exists():return {}
    rec=json.loads(path.read_text())
    if rec.get('source_sha256')!=r.get('sha256'):return {}
    segments=rec['segments']
    def bearing(line):
        a,b=line
        return math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))
    def difference(a,b):
        return abs((a-b+180)%360-180)
    supported={}
    for k,obs in segments.items():
        i=int(k);line=obs['line'];angle=bearing(line)
        if i>=len(rays) or rays[i] is None or difference(angle,rays[i])>12:continue
        for j in [i-1,i+1]:
            neighbor=segments.get(str(j))
            if neighbor and difference(angle,bearing(neighbor['line']))<15:
                supported[k]=line
                break
    return supported
