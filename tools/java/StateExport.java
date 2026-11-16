// Ports Observation accessors, Epsilon 6a3698f. Added 2026-11-16.
// EpsilonJAX contributors, GPL-3.0-only.
package com.epsilon.prism.model;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.core.*;
import com.epsilon.prism.observe.Observation;
import com.epsilon.prism.observe.ObservationSchema.EventKind;
import com.epsilon.prism.input.ScoreProbe;
import java.util.*;

/** Engine-neutral v1 state. No HostBatch features or win projections in inputs. */
final class StateExport {
  private static int b(boolean value) { return value ? 1 : 0; }
  private static int ordinal(Enum<?> value) { return value == null ? -1 : value.ordinal(); }
  static Map<String,int[]> row(Observation o) {
    Map<String,int[]> s = new LinkedHashMap<>();
    s.put("round",new int[]{o.decisionKind().ordinal(),o.observer(),o.dealer(),o.kyoku(),o.honba(),o.kyotaku(),
      o.remainingWall(),b(o.furitenTemporary()),ordinal(o.lastEvent())+1,o.lastEventSeat(),o.lastEventTile(),
      b(o.lastEventAka()),b(o.lastEventRinshan()),ordinal(o.lastKanKind()),b(o.deferredDora())});
    int[] hand = new int[34], red = new int[3], scores = new int[4], riichi = new int[4], ippatsu = new int[4];
    o.handCounts(hand);
    for (int i=0;i<3;i++) red[i] = (o.handAkaMask() >> i)&1;
    for (int i=0;i<4;i++) {scores[i]=o.score(i);riichi[i]=o.riichi(i).ordinal();ippatsu[i]=b(o.ippatsu(i));}
    s.put("hand",hand);s.put("hand_red",red);s.put("scores",scores);s.put("riichi",riichi);s.put("ippatsu",ippatsu);
    s.put("initial_indicator",new int[]{o.indicatorTile(0),b((o.indicatorAkaMask() & (1 << (o.indicatorTile(0)/9)))!=0)});
    int[] events = new int[128*10], melds = new int[4*4*5], legal = new int[32*5];
    Arrays.fill(events,-1);Arrays.fill(melds,-1);Arrays.fill(legal,-1);
    int[] meldCount = new int[4];
    int at=0, nextIndicator=0;
    for (int e=0;e<o.events();e++) {
      int author=o.eventAuthor(e);
      int[] ev;
      if (o.eventKind(e)==EventKind.DISCARD) {
        ev=new int[]{0,author,o.discardTile(e),b(o.discardAka(e)),b(o.discardTsumogiri(e)),b(o.discardRiichi(e)),o.discardCalledBy(e),-1,-1,-1};
      } else {
        Meld m=o.meld(e);
        int source=m.relativeSource().playerOffset();
        source=source<0 ? -1 : (author+source)%4;
        ev=new int[]{m.type().ordinal()+1,author,m.baseTileType(),0,0,0,-1,m.calledTileType(),source,m.akaSource().ordinal()};
        int slot=meldCount[author];
        if (m.type()==Meld.Type.KAKAN) {
          for (int i=0;i<meldCount[author];i++) if (melds[(author*4+i)*5]==1 && melds[(author*4+i)*5+1]==m.baseTileType()) {slot=i;break;}
        } else meldCount[author]++;
        int offset=(author*4+slot)*5;
        int relativeSource=m.relativeSource().playerOffset();
        int[] value={m.type().ordinal(),m.baseTileType(),m.calledTileType(),relativeSource,m.akaSource().ordinal()};
        System.arraycopy(value,0,melds,offset,5);
      }
      System.arraycopy(ev,0,events,at++*10,10);
      while (nextIndicator<o.kanDoraIndicators() && o.kanDoraEvent(nextIndicator)==e) {
        int tile=o.indicatorTile(nextIndicator+1);
        int[] indicator={6,-1,tile,b((o.indicatorAkaMask() & (1 << (tile/9)))!=0),0,0,-1,-1,-1,-1};
        System.arraycopy(indicator,0,events,at++*10,10);nextIndicator++;
      }
    }
    for (int a=0;a<o.legalActions();a++) {
      Action action=o.action(a);
      int[] value={action.type().ordinal(),action.tileType(),action.tileSelection().ordinal(),
        action.type()==Action.Type.CHI ? action.chiSequenceBaseTileType() : -1,action.toIndex()};
      System.arraycopy(value,0,legal,a*5,5);
    }
    s.put("events",events);s.put("event_head",new int[]{0});s.put("event_count",new int[]{at});
    s.put("melds",melds);s.put("legal",legal);s.put("legal_count",new int[]{o.legalActions()});
    return s;
  }
  static void write(Export.Npz npz, NDManager scope, List<Observation> rows) throws Exception {
    List<Map<String,int[]>> states=rows.stream().map(StateExport::row).toList();
    for (String key:states.getFirst().keySet()) {
      int width=states.getFirst().get(key).length;
      int[] values=new int[rows.size()*width];
      for(int r=0;r<rows.size();r++) System.arraycopy(states.get(r).get(key),0,values,r*width,width);
      long[] shape=switch(key) {
        case "events" -> new long[]{rows.size(),128,10};
        case "melds" -> new long[]{rows.size(),4,4,5};
        case "legal" -> new long[]{rows.size(),32,5};
        case "event_head","event_count","legal_count" -> new long[]{rows.size()};
        default -> new long[]{rows.size(),width};
      };
      npz.array("STATE_"+key,scope.create(values,new Shape(shape)));
    }
  }
  static void writeScores(Export.Npz npz, NDManager scope, List<Observation> rows) throws Exception {
    int maxTransitions=rows.stream().mapToInt(Observation::transitions).max().orElseThrow();
    Map<String,long[]> dimensions=Map.of("COUNTS",new long[]{34},"MELDS",new long[]{4,5},"RED",new long[]{3},
        "RIICHI",new long[]{},"MASK",new long[]{34},"SCORES",new long[]{34,2,2,2,3});
    List<Map<String,int[]>> probes=rows.stream().map(ScoreProbe::capture).toList();
    for(var entry:dimensions.entrySet()) {
      int width=1;
      for(long d:entry.getValue())width*=Math.toIntExact(d);
      int[] values=new int[rows.size()*maxTransitions*width];
      for(int r=0;r<rows.size();r++) {
        int[] source=probes.get(r).get(entry.getKey());
        System.arraycopy(source,0,values,r*maxTransitions*width,source.length);
      }
      long[] shape=new long[entry.getValue().length+2];shape[0]=rows.size();shape[1]=maxTransitions;
      System.arraycopy(entry.getValue(),0,shape,2,entry.getValue().length);
      npz.array("PROBE_"+entry.getKey(),scope.create(values,new Shape(shape)));
    }
  }
}
