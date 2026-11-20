// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.action.Action.Type.*;
import static com.epsilon.mahjong.action.Action.TileSelection.*;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.*;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.tile.Face;
import java.util.*;
import com.epsilon.prism.model.Constructed3P.Scene;
import com.epsilon.prism.model.Constructed3P.Decision;

/** Fixed deal/draw/replacement recipes only. No seed, search, or sampled policy. */
final class ConstructedState3P {
  static final String A="19m258p147s369s67z", C="19m369p258s369s57z";
  static final String B="19m6789p56789s56z", D="1199m678p567s137z";
  static void take(Scene s,int who,Action.Type type,int tile,Action.TileSelection selection) {
    s.choose(who,Action.code(type,tile,selection));
  }
  static void discard(Scene s,int who,int tile,boolean drawn) {
    take(s,who,DAHAI,tile,drawn?TSUMOGIRI:NON_AKA);
  }
  static void nuki(Scene s,int who) {s.choose(who,Action.code(NUKI));}
  static void finish(Scene s,String name) {
    if(s.boundary==Boundary.DECISIONS)throw new IllegalStateException(name+": did not finish");
    var end=s.engine.roundEnd();var next=end.next();
    int[] delta=new int[3],scores=new int[3];
    for(int i=0;i<3;i++){delta[i]=end.delta(i);scores[i]=next.score(i);}
    Map<String,Object> record=new LinkedHashMap<>();
    record.put("scene",name);record.put("boundary",s.boundary.name());record.put("delta",delta);record.put("scores",scores);
    record.put("round",next.round());record.put("honba",next.honba());record.put("game_over",next.gameOver());
    record.put("before_scores",s.start.scores());record.put("before_round",s.start.round());record.put("before_honba",s.start.honba());
    record.put("dealer_outcome",com.epsilon.mahjong.rules.Progression.dealerOutcome(end.outcome(),s.start.round()%3).ordinal());
    s.owner.endings.add(record);
  }
  static Corpus3P corpus() {
    Corpus3P corpus=new Corpus3P();
    Constructed3P.addCases(corpus);
    corpus.run("two-north-rons", run -> {
      List<Decision> out=run.rows;
      Scene two=run.scene("19m258p147s369s5z6z","123p456p789s111z4z","789p123s456s333z4z","4z","8p",
          new RoundStart(TENHOU_3P,0,2,1,new int[]{34000,35000,35000}));
      out.add(two.capture(0,"two-north-rons/before"));nuki(two,0);
      if(two.engine.decisions().size()!=2)throw new IllegalStateException("two North rons missing");
      out.add(two.capture(1,"two-north-rons/seat1"));out.add(two.capture(2,"two-north-rons/seat2"));
      two.play("1:RON_AGARI","2:RON_AGARI");finish(two,"two-north-rons");
    });
    corpus.run("red-pon", run -> {
      List<Decision> out=run.rows;
      Scene redPon=run.scene(A,"055p123s789s11z3z4z",C,"8s","");
      discard(redPon,0,13,false);out.add(redPon.capture(1,"pon/red-and-plain-consumption"));
      take(redPon,1,PON,13,AKA);out.add(redPon.capture(1,"pon/red-post-call-discards"));
    });
    corpus.run("daiminkan", run -> {
      List<Decision> out=run.rows;
      Scene openKan=run.scene("19m158p147s369s67z","111p234s678s11z5z6z",C,"2p","4z7s");
      discard(openKan,0,9,false);out.add(openKan.capture(1,"daiminkan/response"));
      take(openKan,1,DAIMINKAN,9,NOT_APPLICABLE);out.add(openKan.capture(1,"daiminkan/pending-kita"));
      nuki(openKan,1);openKan.passResponses();out.add(openKan.capture(1,"daiminkan/post-kita-replacement"));
    });
    corpus.run("ippatsu", run -> {
      List<Decision> out=run.rows;
      Scene timing=run.scene("19m258p369s147s5z6z","123p456p789s11z44z",C,"9p2z8p4z","5s");
      timing.play("0:DAHAI_TSUMOGIRI(9p)");timing.play("1:RIICHI_TSUMOGIRI(S)");timing.play("2:DAHAI_TSUMOGIRI(8p)");
      nuki(timing,0);out.add(timing.capture(1,"ippatsu/north-ron-before-pass"));
      timing.play();out.add(timing.capture(0,"ippatsu/replacement-after-pass"));
      if(timing.capture(0,"check").observation().ippatsu(1))throw new IllegalStateException("ippatsu survived kita passes");
    });
    corpus.run("riichi-north", run -> {
      List<Decision> out=run.rows;
      Scene riichi=run.scene("123p456p789s11z44z",A,C,"2z8p9p4z","5s");
      riichi.play("0:RIICHI_TSUMOGIRI(S)");riichi.play("1:DAHAI_TSUMOGIRI(8p)");riichi.play("2:DAHAI_TSUMOGIRI(9p)");
      out.add(riichi.capture(0,"riichi/drawn-north/decline-tsumo"));nuki(riichi,0);riichi.passResponses();
      out.add(riichi.capture(0,"riichi/kita-persistent-furiten"));
    });
    corpus.run("north-bonus", run -> {
      List<Decision> out=run.rows;
      Scene bonus=run.scene("123p456p789s11z44z",A,C,"4z","1s",RoundStart.first(TENHOU_3P),Face.SHA);
      out.add(bonus.capture(0,"north-bonus/held-indicator-dora"));nuki(bonus,0);bonus.passResponses();
      out.add(bonus.capture(0,"north-bonus/extracted-indicator-dora"));
    });
    corpus.run("pending-dora", run -> {
      List<Decision> out=run.rows;
      Scene pending=run.scene("22p19m58s9p123456z","123s456s789p222z4z","34p111s789s456p99s","7z2p8p1z2p","4z5s");
      pending.play("0:DAHAI(E)");pending.play("1:DAHAI_TSUMOGIRI(2p)");pending.play("0:PON(2p)");pending.play("0:DAHAI(S)");pending.passResponses();
      pending.play("1:DAHAI_TSUMOGIRI(8p)");pending.play("2:DAHAI_TSUMOGIRI(E)");pending.play("0:KAKAN(2p)");
      pending.passResponses();out.add(pending.capture(0,"pending-dora/kita-turn"));nuki(pending,0);
      out.add(pending.capture(1,"pending-dora/north-ron-hidden"));pending.play();
      out.add(pending.capture(0,"pending-dora/revealed-before-replacement"));
    });
    corpus.run("eight-replacements", run -> {
      List<Decision> out=run.rows;
      Scene eight=run.scene("1111p222p333p444p",B,D,"4z","444z2p3p4p5z6z");
      for(int i=0;i<4;i++){out.add(eight.capture(0,"eight-replacements/kita-"+i));nuki(eight,0);eight.passResponses();}
      for(int tile=9;tile<=12;tile++){take(eight,0,ANKAN,tile,NOT_APPLICABLE);out.add(eight.capture(0,"eight-replacements/kan-"+(tile-8)));}
    });
    corpus.run("fifth-copy-north", run -> {
      List<Decision> out=run.rows;
      Scene fifth=run.scene("123p456p789s4444z",B,D,"1s","111s");
      for(int i=0;i<3;i++){nuki(fifth,0);fifth.passResponses();}
      out.add(fifth.capture(0,"fifth-copy-north/riichi-discard-with-no-wait"));
    });

    String[] shapes={"1111m99m22p33s5z67z","11m9999m22p33s5z67z","1199m1122p3344s5z"};
    for(int i=0;i<shapes.length;i++) {
      int shape=i;
      corpus.run("restricted-man/shape-"+shape,run -> run.rows.add(run.scene(shapes[shape],"123p456s789p1267z","456p123s789s2356z","8p","",
          RoundStart.first(TENHOU_3P),shape==1?Face.M1:Face.M9).capture(0,"restricted-man/shape-"+shape)));
    }
    corpus.run("near-haitei",run -> {
      List<Decision> out=run.rows;
      Scene late=run.scene("123p456p789s11z44z",A,C,"","4z");
      while(late.capture(late.engine.decisions().seat(0),"drain").observation().remainingWall()>6) {
        var d=late.capture(late.engine.decisions().seat(0),"drain");
        int tile=d.observation().lastEventTile();boolean red=d.observation().lastEventAka();
        late.choose(late.engine.decisions().seat(0),Action.discard(tile,red,true,false));late.passResponses();
      }
      var original=late.capture(0,"near-haitei/before-kita");out.add(original);
      int pivot=original.observation().lastEventTile();boolean pivotRed=original.observation().lastEventAka();
      nuki(late,0);late.passResponses();out.add(late.capture(0,"near-haitei/riichi-on-replacement"));
      late.choose(0,Action.discard(pivot,pivotRed,false,true));late.passResponses();
    });
    for(int round:new int[]{0,1})for(boolean ron:new boolean[]{false,true}) {
      String name="pao/earlier-ankan/"+(round==0?"child":"dealer")+(ron?"-split-ron":"-tsumo")+"-two-honba";
      corpus.run(name,run -> {
        List<Decision> out=run.rows;
        RoundStart paoStart=new RoundStart(TENHOU_3P,round,2,0,new int[]{35000,35000,35000});
        String live=(round==0?"7p":"")+(ron?"8p6z7z2p1p":"8p6z7z2p3s1p");
        // 23p/99s/E leaves E as the post-red-pon discard. Discarding a tile from
        // the old complete 123p/99s tail necessarily created river furiten.
        Scene pao=run.scene("19m6789p56789s16z","5555z66z77z23p99s1z",D,live,"8s",paoStart);
        if(round==0){discard(pao,0,15,true);pao.passResponses();}
        take(pao,1,ANKAN,31,NOT_APPLICABLE);discard(pao,1,16,false);pao.passResponses();
        discard(pao,2,32,true);take(pao,1,PON,32,NON_AKA);discard(pao,1,25,false);pao.passResponses();
        discard(pao,2,33,true);take(pao,1,PON,33,NON_AKA);discard(pao,1,27,false);pao.passResponses();
        discard(pao,2,10,true);pao.passResponses();
        if(ron)discard(pao,0,9,true);else {discard(pao,0,20,true);pao.passResponses();}
        if(ron) {
          SeatView winner=pao.engine.view(1);
          if(winner.furiten()||(winner.waits()&winner.riverKinds(1))!=0 || (winner.waits()&(1L<<9))==0)
            throw new IllegalStateException("pao ron must wait on 1p/4p without missed-win or river furiten");
        }
        out.add(pao.capture(1,name));pao.choose(1,Action.code(ron?RON_AGARI:TSUMO_AGARI));finish(pao,name);
      });
    }
    int[][] points={{39000,33000,33000},{35000,35000,35000},{100,52400,52500},{40000,40000,25000}};
    for(int round:new int[]{5,8})for(int c=0;c<points.length;c++)for(int winner:new int[]{0,2}) {
      int context=c;
      String name="progression/round-"+round+"/case-"+context+"/winner-"+winner;
      corpus.run(name,run -> {
        List<Decision> out=run.rows;
        String[] h={A,C,"123p456p789s11z33z"};
        if(winner==0){String temp=h[0];h[0]=h[2];h[2]=temp;}
        // Dealer is seat 2 in both South 3 and West 3. Discard one full cycle
        // before the winning draw so it cannot receive first-draw yakuman.
        Scene end=run.scene(h[0],h[1],h[2],winner==2?"8p8s9p3z":"8p8s9p7p3z","",
            new RoundStart(TENHOU_3P,round,2,0,points[context]));
        discard(end,2,16,true);end.passResponses();discard(end,0,25,true);end.passResponses();
        discard(end,1,17,true);end.passResponses();
        if(winner==0){discard(end,2,15,true);end.passResponses();}
        out.add(end.capture(winner,name));
        end.choose(winner,Action.code(TSUMO_AGARI));finish(end,name);
      });
    }
    return corpus;
  }
}
