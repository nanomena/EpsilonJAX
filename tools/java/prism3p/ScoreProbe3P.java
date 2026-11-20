// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import com.epsilon.agent.facts.*;
import com.epsilon.agent.facts.WaitScores.Method;
import com.epsilon.agent.facts.WaitScores.WinningTile;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.*;
import com.epsilon.mahjong.score.*;
import java.util.*;

/** Independent AfterHand/ShapeAnalysis/WaitScoring/WaitScores oracles. */
public final class ScoreProbe3P {
  public static final Map<String,long[]> DIMENSIONS=Map.ofEntries(
      Map.entry("COUNTS",new long[]{34}),Map.entry("MELDS",new long[]{4,5}),
      Map.entry("RED",new long[]{3}),Map.entry("NUKI",new long[]{}),Map.entry("RIICHI",new long[]{}),
      Map.entry("MASK",new long[]{34}),Map.entry("UKEIRE",new long[]{34}),
      Map.entry("DISTANCE",new long[]{4}),Map.entry("SCORES",new long[]{34,2,2,2,4}));
  public static Map<String,int[]> capture(Observation o) {
    EventTable events=new EventTable(TENHOU_3P);
    TileCounts tiles=new TileCounts(TENHOU_3P);
    SeatFacts seats=new SeatFacts(TENHOU_3P);
    events.load(o,tiles,seats);
    TransitionHands hands=new TransitionHands();hands.load(o,tiles,seats);
    ShapeAnalysis shapes=new ShapeAnalysis(TENHOU_3P);shapes.reset();
    WaitScoring waits=new WaitScoring(TENHOU_3P);
    WaitScores details=new WaitScores(TENHOU_3P);
    int n=o.transitions(),t=0;
    Map<String,int[]> result=new LinkedHashMap<>();
    for(var e:DIMENSIONS.entrySet()) {int width=1;for(long d:e.getValue())width*=Math.toIntExact(d);result.put(e.getKey(),new int[n*width]);}
    Arrays.fill(result.get("MELDS"),-1);
    for(int a=0;a<o.legalActions();a++)for(int i=0;i<o.transitionsOf(a);i++,t++) {
      Action action=o.action(a);AfterHand after=hands.move(a,i);
      if(TransitionHands.terminal(action.type()))continue;
      for(int k=0;k<34;k++)result.get("COUNTS")[t*34+k]=after.count(k);
      for(int m=0;m<after.meldCount();m++) {
        Meld meld=after.meld(m);int source=meld.source()==Meld.RelativeSource.NONE ? -1 : meld.source().seat(0,3);
        int[] value={meld.type().ordinal(),meld.base(),meld.called(),source,meld.aka().ordinal()};
        System.arraycopy(value,0,result.get("MELDS"),(t*4+m)*5,5);
      }
      // AfterHand.dora counts owned red; reconstruct their mask from its melds.
      long reds=0;
      WinContext probe=details.context();probe.clear();after.writeTo(probe);
      reds=probe.redFives();
      for(int m=0;m<after.meldCount();m++)if(after.meld(m).red())reds|=after.meld(m).kinds() & com.epsilon.mahjong.tile.Tiles.FIVES;
      for(int suit=0;suit<3;suit++)result.get("RED")[t*3+suit]=(int)((reds>>(suit*9+4))&1);
      result.get("NUKI")[t]=after.nuki();
      boolean nukiMade=false;for(int seat=0;seat<3;seat++)nukiMade|=o.nuki(seat)>0;
      RiichiState riichi=action.type()==Action.Type.RIICHI_DAHAI ?
          (o.beforeFirstDiscard(0)&&!o.callMade()&&!nukiMade ? RiichiState.DOUBLE_RIICHI:RiichiState.RIICHI):o.riichi(0);
      result.get("RIICHI")[t]=riichi.ordinal();
      shapes.analyze(after,tiles,hands.slot());
      int[] ds={shapes.minimum(),shapes.standard(),shapes.chiitoi(),shapes.kokushi()};
      System.arraycopy(ds,0,result.get("DISTANCE"),t*4,4);
      long mask=shapes.waits();
      for(int k=0;k<34;k++) {result.get("MASK")[t*34+k]=(int)((mask>>k)&1);result.get("UKEIRE")[t*34+k]=(int)((shapes.ukeire()>>k)&1);}
      if(mask==0)continue;
      waits.score(after,mask,tiles,o,PublicSeatFacts.seatWindTile(o,0),riichi);
      for(int stance=0;stance<(riichi==RiichiState.NONE ? 1:2);stance++) {
        probe.clear();after.writeTo(probe);probe.setWinds(PublicSeatFacts.seatWindTile(o,0),o.roundWindTile());
        for(int k=0;k<o.indicators();k++)probe.addIndicator(o.indicatorTile(k));
        probe.setRiichi(stance==0 ? RiichiState.NONE:riichi,false);
        details.load(mask,tiles.unseenRed());
        for(int w=0;w<details.waits();w++)for(Method method:Method.values())for(WinningTile red:WinningTile.values()) {
          WinScore score=details.score(w,method,red);
          if(score.base()!=waits.basePoints(w,WaitScoring.Stance.values()[stance],method,red) || score.han()!=waits.han(w,WaitScoring.Stance.values()[stance],method,red))throw new IllegalStateException("wait oracle disagreement");
          int at=(((((t*34+details.wait(w))*2+stance)*2+method.ordinal())*2+red.ordinal())*4);
          int[] value={score.base(),score.han(),score.fu(),score.yakuman()};
          System.arraycopy(value,0,result.get("SCORES"),at,4);
        }
      }
    }
    return result;
  }
}
