// Uses original WaitScoring / TransitionHands, Epsilon 6a3698f.
// Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
package com.epsilon.prism.input;

import com.epsilon.calculate.scoring.*;
import com.epsilon.core.*;
import com.epsilon.prism.observe.Observation;
import java.util.*;

/** Independent reference for every available wait/stance/method/red score. */
public final class ScoreProbe {
  public static Map<String,int[]> capture(Observation o) {
    EventTable events=new EventTable();events.load(o);
    TileCounts tiles=new TileCounts();tiles.load(o,events);
    TransitionHands hands=new TransitionHands();hands.load(o,tiles,events);
    ShapeAnalysis shapes=new ShapeAnalysis();shapes.reset();
    WaitScoring waits=new WaitScoring();
    int n=o.transitions();
    int[] counts=new int[n*34],melds=new int[n*4*5],reds=new int[n*3],riichis=new int[n],
      mask=new int[n*34],scores=new int[n*34*2*2*2*3];
    Arrays.fill(melds,-1);
    int t=0;
    for(int a=0;a<o.legalActions();a++) {
      Action action=o.action(a);
      for(int i=0;i<o.transitionsOf(a);i++,t++) {
        AfterHand after=hands.move(a,i);
        if(TransitionHands.terminal(action.type()))continue;
        shapes.analyze(after,tiles,hands.slot());
        long waitMask=shapes.waits();
        if(waitMask==0)continue;
        for(int tile=0;tile<34;tile++)counts[t*34+tile]=after.count(tile);
        for(int m=0;m<after.meldCount();m++) {
          Meld meld=after.meld(m);
          int[] value={meld.type().ordinal(),meld.baseTileType(),meld.calledTileType(),meld.relativeSource().playerOffset(),meld.akaSource().ordinal()};
          System.arraycopy(value,0,melds,(t*4+m)*5,5);
        }
        for(int suit=0;suit<3;suit++)reds[t*3+suit]=(after.ownedAkaMask()>>suit)&1;
        RiichiState riichi=action.type()==Action.Type.RIICHI_DAHAI ?
          (o.beforeFirstDiscard(0)&&!o.callMade()?RiichiState.DOUBLE_RIICHI:RiichiState.RIICHI) : o.riichi(0);
        riichis[t]=riichi.ordinal();
        waits.score(after,waitMask,tiles,SeatFacts.seatWindTile(o,0),o.roundWindTile(),riichi);
        for(int w=0;w<waits.waits();w++) {
          int tile=waits.waitTile(w);mask[t*34+tile]=1;
          for(var stance:WaitScoring.Stance.values())for(var method:WinMethod.values())for(var red:WaitScoring.WinningTile.values()) {
            if(stance==WaitScoring.Stance.RIICHI&&riichi==RiichiState.NONE)continue;
            if(!waits.available(w,stance,method,red))continue;
            int methodIndex=method==WinMethod.RON?0:1;
            int at=(((((t*34+tile)*2+stance.ordinal())*2+methodIndex)*2+red.ordinal())*3);
            scores[at]=waits.basePoints(w,stance,method,red);
            scores[at+1]=waits.han(w,stance,method,red);
            scores[at+2]=waits.fu(w,stance,method,red);
          }
        }
      }
    }
    return Map.of("COUNTS",counts,"MELDS",melds,"RED",reds,"RIICHI",riichis,"MASK",mask,"SCORES",scores);
  }
}
