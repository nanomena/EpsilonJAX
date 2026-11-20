// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationSchema.EventKind;
import com.epsilon.mahjong.action.*;
import com.epsilon.prism.input.ScoreProbe3P;
import java.util.*;

/** Primitive observation state only: never copy network features into STATE_*. */
final class StateExport3P {
  static int b(boolean x) { return x ? 1 : 0; }
  static int ordinal(Enum<?> x) { return x == null ? -1 : x.ordinal(); }
  static Map<String,int[]> row(Constructed3P.Decision decision) {
    Observation o=decision.observation();
    Map<String,int[]> s = new LinkedHashMap<>();
    s.put("schema_version", new int[]{2});
    s.put("flags", new int[]{b(o.firstCycle()), b(o.callMade())});
    s.put("round", new int[]{o.decisionKind().ordinal(),o.observer(),o.dealer(),o.kyoku(),o.honba(),o.kyotaku(),
        o.remainingWall(),b(o.furitenTemporary()),ordinal(o.lastEvent())+1,o.lastEventSeat(),o.lastEventTile(),
        b(o.lastEventAka()),b(o.lastEventRinshan()),ordinal(o.lastKanKind()),b(o.deferredDora())});
    int[] hand = new int[34], red = new int[3], scores = new int[3], riichi = new int[3], ippatsu = new int[3];
    o.handCounts(hand);
    for(int i=0;i<3;i++) {red[i]=(o.handAkaMask()>>i)&1;scores[i]=o.score(i);riichi[i]=o.riichi(i).ordinal();ippatsu[i]=b(o.ippatsu(i));}
    s.put("hand",hand);s.put("hand_red",red);s.put("scores",scores);s.put("riichi",riichi);s.put("ippatsu",ippatsu);
    s.put("initial_indicator", new int[]{o.indicatorTile(0),decision.indicatorReds()[0]});
    int[] events = new int[128*10], melds = new int[3*4*5], legal = new int[32*5], counts = new int[3];
    Arrays.fill(events,-1);Arrays.fill(melds,-1);Arrays.fill(legal,-1);
    int at=0, next=0;
    for(int e=0;e<o.events();e++) {
      int who=o.eventAuthor(e);
      int[] ev;
      if(o.eventKind(e)==EventKind.DISCARD) {
        ev=new int[]{0,who,o.discardTile(e),b(o.discardAka(e)),b(o.discardTsumogiri(e)),b(o.discardRiichi(e)),o.discardCalledBy(e),-1,-1,-1};
      } else if(o.eventKind(e)==EventKind.NUKI) {
        ev=new int[]{7,who,30,0,0,0,-1,-1,-1,-1};
      } else {
        Meld m=o.meld(e);
        int source=m.source()==Meld.RelativeSource.NONE ? -1 : m.source().seat(who,3);
        ev=new int[]{m.type().ordinal()+1,who,m.base(),0,0,0,-1,m.called(),source,m.aka().ordinal()};
        int slot=counts[who];
        if(m.type()==Meld.Type.KAKAN) {
          slot=-1;
          for(int i=0;i<counts[who];i++) if(melds[(who*4+i)*5]==1 && melds[(who*4+i)*5+1]==m.base())slot=i;
          if(slot<0)throw new IllegalStateException("kakan without pon");
        } else counts[who]++;
        int[] value={m.type().ordinal(),m.base(),m.called(),source,m.aka().ordinal()};
        System.arraycopy(value,0,melds,(who*4+slot)*5,5);
      }
      System.arraycopy(ev,0,events,at++*10,10);
      while(next<o.kanDoraIndicators() && o.kanDoraEvent(next)==e) {
        int tile=o.indicatorTile(next+1);
        int[] indicator={6,-1,tile,decision.indicatorReds()[next+1],0,0,-1,-1,-1,-1};
        System.arraycopy(indicator,0,events,at++*10,10);next++;
      }
    }
    if(at>91 || o.legalActions()>32)throw new IllegalStateException("state capacity");
    for(int a=0;a<o.legalActions();a++) {
      Action action=o.action(a);
      int[] value={action.type().ordinal(),action.tile(),action.selection().ordinal(),-1,action.code()};
      System.arraycopy(value,0,legal,a*5,5);
    }
    s.put("events",events);s.put("event_head",new int[]{0});s.put("event_count",new int[]{at});
    s.put("melds",melds);s.put("legal",legal);s.put("legal_count",new int[]{o.legalActions()});
    return s;
  }
  static void write(Export3P.Npz npz, NDManager scope, List<Constructed3P.Decision> decisions) throws Exception {
    var states=decisions.stream().map(StateExport3P::row).toList();
    for(String key:states.getFirst().keySet()) {
      int width=states.getFirst().get(key).length;
      int[] data=new int[decisions.size()*width];
      for(int r=0;r<decisions.size();r++)System.arraycopy(states.get(r).get(key),0,data,r*width,width);
      long[] dims=switch(key) {
        case "events" -> new long[]{decisions.size(),128,10};
        case "melds" -> new long[]{decisions.size(),3,4,5};
        case "legal" -> new long[]{decisions.size(),32,5};
        case "schema_version","event_head","event_count","legal_count" -> new long[]{decisions.size()};
        default -> new long[]{decisions.size(),width};
      };
      npz.array("STATE_"+key,scope.create(data,new Shape(dims)));
    }
    int max=decisions.stream().mapToInt(d -> d.observation().transitions()).max().orElseThrow();
    var probes=decisions.stream().map(d -> ScoreProbe3P.capture(d.observation())).toList();
    for(var entry:ScoreProbe3P.DIMENSIONS.entrySet()) {
      int width=1;for(long d:entry.getValue())width*=Math.toIntExact(d);
      int[] data=new int[decisions.size()*max*width];
      for(int r=0;r<decisions.size();r++) {int[] p=probes.get(r).get(entry.getKey());System.arraycopy(p,0,data,r*max*width,p.length);}
      long[] dims=new long[entry.getValue().length+2];dims[0]=decisions.size();dims[1]=max;
      System.arraycopy(entry.getValue(),0,dims,2,entry.getValue().length);
      npz.array("PROBE_"+entry.getKey(),scope.create(data,new Shape(dims)));
    }
  }
}
