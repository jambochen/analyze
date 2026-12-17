# 開賽批重新配對展示

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Vite、React、TypeScript、shadcn/ui、Tailwind v4，vite-plugin-singlefile 打包。

## Users

成果展觀眾與現場講解者；在筆電上看一批真實開賽配對，再看重新配對後每局預測得分與分差的變化。

## Product Purpose

用真實開賽批展示：固定玩家與執棋顏色，只換對手，能讓模型預測的對局更接近五五開，以及不同重配目標各自的代價。

## Operating Context

離線以 file:// 開啟單一 HTML，不公開託管。一批為原配、重配兩步；支援鍵盤與滑鼠，換用時重置合計。

## Capabilities and Constraints

2014 年 10 至 12 月 arena 開賽批，4 至 12 局，基準模型以一至九月估計。無帳號、賽事、對局編號或日期，評分取整到十分。重配沒有實際賽果，以歷史相近對局的平均得分作檢查，不稱實際結果；機率配法以同一模型最佳化與評分；展示批次是少數可明顯重配的開賽批；RD 大使預測靠近一半。

## Brand Commitments

承接 ../poster/poster.template.html 的紙色、深綠、紅、淡金，以及思源宋體與思源黑體。

## Evidence on Hand

求解與預測共用 scripts/matching_objectives.py、scripts/matching_probabilities.py；匯出時逐批斷言合法指派與各目標不比原配差。
